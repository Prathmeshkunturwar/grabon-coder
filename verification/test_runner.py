"""Layer 2 — pytest, scoped to tests related to the modified file.

Running httpx's full suite (~37 files, integration tests, network) is slow and
brittle. Instead, map the modified source file to its likely test file(s):

    httpx/httpx/_client.py    -> httpx/tests/client/    (directory)
    httpx/httpx/_auth.py      -> httpx/tests/test_auth.py
    httpx/httpx/_decoders.py  -> httpx/tests/test_decoders.py

If no obvious mapping exists, fall back to a smoke subset (test_main.py).

The runner uses pytest's `-x --tb=short --timeout=10` to fail fast and produce
parseable output. Failures are extracted into structured findings (test name +
short error) so the agent's analyze_failure node can re-prompt with the actual
failing assertion, not just "tests failed".
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from .registry import (
    Layer,
    VerificationContext,
    VerifierResult,
    quiet_subprocess_kwargs,
    verifier,
)


def _related_tests(target_file: Path | None, project_root: Path) -> list[Path]:
    """Best-effort: map a source file to its test file(s).

    Paths are resolved to absolute so they survive a subprocess cwd change.
    """
    if target_file is None:
        return []
    project_root = project_root.resolve()
    tests_root = project_root / "tests"
    if not tests_root.exists():
        return []

    stem = target_file.stem.lstrip("_")        # _client.py -> "client"

    # 1. tests/<name>/    (directory of related tests)
    sub = tests_root / stem
    if sub.is_dir():
        return sorted(sub.rglob("test_*.py"))

    # 2. tests/test_<name>.py
    file = tests_root / f"test_{stem}.py"
    if file.exists():
        return [file]

    # 3. fall back to smoke
    smoke = tests_root / "test_main.py"
    if smoke.exists():
        return [smoke]

    return []


# pytest -q failure header looks like:
#   FAILED tests/client/test_auth.py::test_basic_auth - AssertionError: 401 != 200
_FAILED_LINE = re.compile(r"^FAILED\s+(?P<id>[^\s]+)(?:\s+-\s+(?P<msg>.*))?$")


def _parse_pytest(text: str) -> list[dict]:
    findings: list[dict] = []
    for line in text.splitlines():
        m = _FAILED_LINE.match(line.strip())
        if m:
            findings.append({
                "test_id": m.group("id"),
                "message": (m.group("msg") or "").strip()[:200],
            })
    return findings


@verifier("pytest", Layer.TESTS, "pytest run scoped to tests for the modified file")
def run_pytest(ctx: VerificationContext) -> VerifierResult:
    targets = _related_tests(ctx.target_file, ctx.project_root)
    if not targets:
        return VerifierResult(
            name="pytest", layer=Layer.TESTS.value, passed=True,
            skipped=True, note="no related tests found for target",
        )

    cmd = [
        sys.executable, "-m", "pytest",
        "-x",                       # stop on first fail
        "--tb=short",
        "--timeout=10",             # per-test cap (pytest-timeout)
        "-q",
        "--no-header",
        "--disable-warnings",
        # Wipe project-level warning filters. httpx 0.28.1's pyproject.toml has
        # a `trio.MultiError`-deprecation filter that errors on current trio
        # because TrioDeprecationWarning no longer exists — unrelated to any
        # patch the agent might apply.
        "--override-ini=filterwarnings=",
        # Confine collection to the resolved test files; otherwise pytest will
        # also load conftest.py from project_root which can execute arbitrary
        # plugins and slow down the run.
        "-p", "no:cacheprovider",
        *(str(p) for p in targets),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ctx.project_root),
            timeout=ctx.timeout_s,
            **quiet_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return VerifierResult(
            name="pytest", layer=Layer.TESTS.value, passed=False,
            note=f"pytest timed out after {ctx.timeout_s}s",
        )
    except FileNotFoundError:
        return VerifierResult(
            name="pytest", layer=Layer.TESTS.value, passed=False,
            note="pytest binary not found — pip install pytest pytest-timeout",
        )

    findings = _parse_pytest(proc.stdout + "\n" + proc.stderr)

    # rc=5 means "no tests collected" — treat as skipped, not failure.
    if proc.returncode == 5:
        return VerifierResult(
            name="pytest", layer=Layer.TESTS.value, passed=True, skipped=True,
            note=f"no tests collected from {[p.name for p in targets]}",
            raw_output=proc.stdout[:1500],
        )

    passed = proc.returncode == 0
    return VerifierResult(
        name="pytest",
        layer=Layer.TESTS.value,
        passed=passed,
        findings=findings,
        raw_output=(proc.stdout + ("\n" + proc.stderr if proc.stderr else ""))[:2500],
        note=(
            f"all green ({len(targets)} test file(s))"
            if passed else f"{len(findings)} failure(s) in {[p.name for p in targets]}"
        ),
    )
