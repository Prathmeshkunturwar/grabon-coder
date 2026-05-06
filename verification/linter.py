"""Layer 1 — static analysis: ruff (lint) + mypy (types).

Both are sub-second on a single file, so they run in series rather than parallel.
ruff first because it catches the cheapest mistakes (unused imports, bad syntax).

Each verifier returns structured findings — file/line/code/message — so the
agent's analyze_failure node can re-prompt the codegen with concrete pointers
(e.g., "F401 unused import 'foo' on line 12") instead of a wall of text.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

from .registry import (
    Layer,
    VerificationContext,
    VerifierResult,
    quiet_subprocess_kwargs,
    verifier,
)


@verifier("ruff", Layer.STATIC, "ruff lint + import order check")
def run_ruff(ctx: VerificationContext) -> VerifierResult:
    if ctx.target_file is None:
        return VerifierResult(
            name="ruff", layer=Layer.STATIC.value, passed=True,
            skipped=True, note="no target_file in context",
        )

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "check",
             str(ctx.target_file), "--output-format=json"],
            timeout=ctx.timeout_s,
            **quiet_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return VerifierResult(
            name="ruff", layer=Layer.STATIC.value, passed=False,
            note=f"ruff timed out after {ctx.timeout_s}s",
        )
    except FileNotFoundError:
        return VerifierResult(
            name="ruff", layer=Layer.STATIC.value, passed=False,
            note="ruff module not importable in this venv -- pip install ruff",
        )

    findings: list[dict] = []
    if proc.stdout:
        try:
            findings = json.loads(proc.stdout)
        except json.JSONDecodeError:
            findings = [{"raw": proc.stdout[:400]}]

    # ruff returns 0 = clean, 1 = findings present, 2 = error. We treat both 0 and
    # 1 as "ran cleanly"; only the body of `findings` decides pass/fail.
    passed = len(findings) == 0
    return VerifierResult(
        name="ruff",
        layer=Layer.STATIC.value,
        passed=passed,
        findings=findings,
        raw_output=(proc.stdout or proc.stderr)[:1500],
        note=f"{len(findings)} finding(s)" if findings else "clean",
    )


# mypy text-mode error line: `path:line: error: msg  [code]`
# Tolerant of Windows drive-letter paths (file part contains a colon).
# Match non-greedy up to the FIRST `:<digits>:` boundary, which is always the line.
_MYPY_LINE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+)(?::(?P<col>\d+))?:\s*"
    r"(?P<level>error|warning|note):\s*(?P<msg>.*?)(?:\s*\[(?P<code>[a-z0-9-]+)\])?$"
)


def _parse_mypy(text: str) -> list[dict]:
    findings: list[dict] = []
    for line in text.splitlines():
        m = _MYPY_LINE.match(line.strip())
        if not m:
            continue
        if m.group("level") == "note":
            continue  # notes attach to the previous error; not actionable on their own
        findings.append({
            "file": m.group("file"),
            "line": int(m.group("line")),
            "col": int(m.group("col")) if m.group("col") else None,
            "level": m.group("level"),
            "code": m.group("code"),
            "message": m.group("msg"),
        })
    return findings


@verifier("mypy", Layer.STATIC, "mypy strict-ish type check on the modified file")
def run_mypy(ctx: VerificationContext) -> VerifierResult:
    if ctx.target_file is None:
        return VerifierResult(
            name="mypy", layer=Layer.STATIC.value, passed=True,
            skipped=True, note="no target_file in context",
        )

    try:
        proc = subprocess.run(
            [
                sys.executable, "-m", "mypy",
                str(ctx.target_file),
                "--follow-imports=silent",   # don't drag in everything httpx imports
                "--show-error-codes",
                "--no-error-summary",
                "--no-color-output",
                "--ignore-missing-imports",  # third-party type stubs aren't installed
            ],
            timeout=ctx.timeout_s,
            **quiet_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return VerifierResult(
            name="mypy", layer=Layer.STATIC.value, passed=False,
            note=f"mypy timed out after {ctx.timeout_s}s",
        )
    except FileNotFoundError:
        return VerifierResult(
            name="mypy", layer=Layer.STATIC.value, passed=False,
            note="mypy module not importable in this venv -- pip install mypy",
        )

    findings = _parse_mypy(proc.stdout)
    passed = proc.returncode == 0 and not findings
    return VerifierResult(
        name="mypy",
        layer=Layer.STATIC.value,
        passed=passed,
        findings=findings,
        raw_output=(proc.stdout or proc.stderr)[:1500],
        note=f"{len(findings)} type error(s)" if findings else "clean",
    )
