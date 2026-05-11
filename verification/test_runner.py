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


# pytest summary FAILURE lines (with -rf flag):
#   FAILED tests/client/test_auth.py::test_basic_auth - AssertionError: 401 != 200
_FAILED_LINE = re.compile(r"^FAILED\s+(?P<id>\S+)(?:\s+-\s+(?P<msg>.*))?$")
# pytest collection / hard-error lines (use a different shape):
#   ERROR tests/test_x.py - ImportError: No module named 'foo'
_ERROR_LINE = re.compile(r"^ERROR\s+(?P<id>\S+)(?:\s+-\s+(?P<msg>.*))?$")


# httpx 0.28.1 has 17 pre-existing test failures on a modern Python 3.12 +
# chardet 5.2 stack — they pass on the original CI environment but fail here.
# Auto-deselecting them keeps the agent verifier honest: a failing test from
# this list means *the agent broke an unrelated test*, not the existing flake.
# Source: full `pytest tests/` run on UNMODIFIED httpx@0.28.1 (see README §6).
PRE_EXISTING_FAILURES: tuple[str, ...] = (
    # chardet 5.2 drift: returns IANA names ('iso8859-15', 'cp1252')
    # where httpx@0.28.1's tests expected legacy names ('ISO-8859-1', 'Windows-1252'):
    "tests/client/test_client.py::test_client_decode_text_using_autodetect",
    "tests/client/test_client.py::test_client_decode_text_using_explicit_encoding",
    "tests/models/test_responses.py::test_response_decode_text_using_autodetect",
    "tests/models/test_responses.py::test_response_no_charset_with_cp_1252_content",
    "tests/test_decoders.py::test_text_decoder_with_autodetect",
    # httpx CLI tool tests are environment-sensitive (subprocess capture drift):
    "tests/test_main.py::test_get",
    "tests/test_main.py::test_json",
    "tests/test_main.py::test_binary",
    "tests/test_main.py::test_redirects",
    "tests/test_main.py::test_follow_redirects",
    "tests/test_main.py::test_post",
    "tests/test_main.py::test_verbose",
    "tests/test_main.py::test_auth",
    # Python 3.12 changed text-mode file detection semantics:
    "tests/test_multipart.py::test_multipart_encode_files_raises_exception_with_text_mode_file",
    # Network-timing flake:
    "tests/test_timeouts.py::test_write_timeout",
)


def _parse_pytest(text: str) -> list[dict]:
    """Extract structured failure rows from pytest's -rf summary output."""
    findings: list[dict] = []
    for line in text.splitlines():
        stripped = line.strip()
        for pat, kind in ((_FAILED_LINE, "failed"), (_ERROR_LINE, "errored")):
            m = pat.match(stripped)
            if m:
                findings.append({
                    "kind": kind,
                    "test_id": m.group("id"),
                    "message": (m.group("msg") or "").strip()[:200],
                })
                break
    return findings


@verifier("pytest", Layer.TESTS, "pytest run scoped to tests for the modified file")
def run_pytest(ctx: VerificationContext) -> VerifierResult:
    targets = _related_tests(ctx.target_file, ctx.project_root)
    if not targets:
        return VerifierResult(
            name="pytest", layer=Layer.TESTS.value, passed=True,
            skipped=True, note="no related tests found for target",
        )

    deselects: list[str] = []
    for nodeid in PRE_EXISTING_FAILURES:
        deselects.extend(["--deselect", nodeid])

    cmd = [
        sys.executable, "-m", "pytest",
        "--tb=short",
        "--timeout=10",             # per-test cap (pytest-timeout)
        "-q",
        "--no-header",
        "--disable-warnings",
        "-rf",                      # emit FAILED summary lines our parser reads
        # Wipe project-level warning filters. httpx 0.28.1's pyproject.toml has
        # a `trio.MultiError`-deprecation filter that errors on current trio
        # because TrioDeprecationWarning no longer exists.
        "--override-ini=filterwarnings=",
        "-p", "no:cacheprovider",
        *deselects,                 # exclude known-flaky pre-existing failures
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
