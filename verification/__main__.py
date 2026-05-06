"""CLI for the verification layer.

  python -m verification list
  python -m verification run <file.py> [--task "..."] [--diff-file <path>]
  python -m verification smoke   # built-in self-test against synthetic clean / broken files
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import textwrap
from pathlib import Path

# Force UTF-8 stdout/stderr on Windows so model-emitted em-dashes etc. don't
# turn into '?' through cp1252. Safe no-op on POSIX (already utf-8 by default).
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from .registry import (  # noqa: E402  (after the encoding fix)
    Layer,
    VerificationContext,
    discover_verifiers,
    run_all,
)


# ----------------------------------------------------------------- printing

_LAYER_GLYPH = {Layer.STATIC.value: "S", Layer.TESTS.value: "T", Layer.REVIEW.value: "R"}


def _print_results(results: list, *, header: str = "") -> None:
    if header:
        print(f"\n=== {header} ===")
    for r in results:
        if r.skipped:
            mark = "-"
        elif r.passed:
            mark = "+"
        else:
            mark = "x"
        layer_g = _LAYER_GLYPH.get(r.layer, "?")
        print(f"  [{mark}] {layer_g} {r.name:<14} {r.duration_ms:6.0f}ms  {r.note}")
        for f in r.findings[:3]:
            print(f"        - {f}")
        if len(r.findings) > 3:
            print(f"        ... +{len(r.findings) - 3} more findings")
        # When a verifier fails without findings, the failure is in raw_output —
        # surface it so the user can see *why* (e.g. a non-JSON LLM response).
        if not r.passed and not r.skipped and not r.findings and r.raw_output:
            preview = r.raw_output[:300].replace("\n", " ")
            print(f"        raw_output[:300]: {preview}")


# ----------------------------------------------------------------- commands

def cmd_list() -> int:
    entries = discover_verifiers()
    print(f"{len(entries)} verifier(s) registered:\n")
    for e in entries:
        print(f"  [{_LAYER_GLYPH.get(e.layer, '?')}] {e.name:<14} {e.layer:<8} -- {e.description}")
    return 0


def cmd_run(file_path: Path, task: str, diff_path: Path | None) -> int:
    if not file_path.exists():
        print(f"file not found: {file_path}", file=sys.stderr)
        return 2
    diff = ""
    if diff_path and diff_path.exists():
        diff = diff_path.read_text(encoding="utf-8")
    elif not diff_path:
        diff = file_path.read_text(encoding="utf-8")  # treat the file itself as the diff

    file_path = file_path.resolve()
    project_root = file_path
    while project_root.parent != project_root and not (project_root / "tests").exists():
        project_root = project_root.parent
    if not (project_root / "tests").exists():
        project_root = file_path.parent  # no test dir found; use file's dir

    ctx = VerificationContext(
        target_file=file_path,
        project_root=project_root,
        diff=diff,
        task_description=task,
    )
    results = run_all(ctx, stop_on_fail=False)
    _print_results(results, header=f"verify {file_path}")

    failed = [r for r in results if not r.passed and not r.skipped]
    print(f"\n{len(results) - len(failed) - sum(1 for r in results if r.skipped)} passed, "
          f"{sum(1 for r in results if r.skipped)} skipped, {len(failed)} failed")
    return 0 if not failed else 1


# ----------------------------------------------------------------- smoke

_CLEAN_PY = textwrap.dedent('''\
    """Tiny module — should pass every static layer."""
    from __future__ import annotations


    def add(a: int, b: int) -> int:
        """Return the sum of two ints."""
        return a + b


    def head(items: list[int]) -> int | None:
        """Return the first int, or None for an empty list."""
        if not items:
            return None
        return items[0]
''')

_DIRTY_PY = textwrap.dedent('''\
    """Deliberately broken — should fail ruff (unused import) and mypy (bad return)."""
    import os                              # unused import (F401)
    from typing import List


    def add(a: int, b: int) -> str:        # mypy: returns int, not str
        return a + b


    def head(items):                       # missing type annotations
        return items[0]
''')


def _smoke() -> int:
    print(f"verification smoke — {len(discover_verifiers())} verifiers registered\n")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        # CLEAN file
        clean = tmp / "clean.py"
        clean.write_text(_CLEAN_PY, encoding="utf-8")
        ctx_clean = VerificationContext(
            target_file=clean, project_root=tmp,
            diff=_CLEAN_PY,
            task_description="A simple two-function module: add() returns the sum, head() returns the first element.",
        )
        results_clean = run_all(ctx_clean, stop_on_fail=False)
        _print_results(results_clean, header="CLEAN file (expect static layers green)")

        # DIRTY file
        dirty = tmp / "dirty.py"
        dirty.write_text(_DIRTY_PY, encoding="utf-8")
        ctx_dirty = VerificationContext(
            target_file=dirty, project_root=tmp,
            diff=_DIRTY_PY,
            task_description="A simple two-function module: add() returns the sum, head() returns the first element.",
        )
        results_dirty = run_all(ctx_dirty, stop_on_fail=False)
        _print_results(results_dirty, header="DIRTY file (expect ruff and mypy to fail)")

    # Quality gates: at least one DIRTY layer must fail; at least one CLEAN layer must pass.
    clean_passes = sum(1 for r in results_clean if r.passed and not r.skipped)
    dirty_fails = sum(1 for r in results_dirty if not r.passed and not r.skipped)
    print(f"\nclean: {clean_passes} layers passed, dirty: {dirty_fails} layers failed")

    if clean_passes < 1:
        print("FAIL: no clean-file verifier passed", file=sys.stderr)
        return 1
    if dirty_fails < 1:
        print("FAIL: no dirty-file verifier caught the planted bugs", file=sys.stderr)
        return 1
    print("OK")
    return 0


# ----------------------------------------------------------------- entry

def main() -> int:
    p = argparse.ArgumentParser(prog="python -m verification")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list registered verifiers")
    p_run = sub.add_parser("run", help="run all verifiers against a file")
    p_run.add_argument("file", type=Path)
    p_run.add_argument("--task", default="", help="task description for the LLM reviewer")
    p_run.add_argument("--diff-file", type=Path, default=None,
                       help="path to a diff file (defaults to the target file content)")
    sub.add_parser("smoke", help="run built-in clean+dirty self-test")
    args = p.parse_args()

    if args.cmd == "list":
        return cmd_list()
    if args.cmd == "run":
        return cmd_run(args.file, args.task, args.diff_file)
    if args.cmd == "smoke":
        return _smoke()
    return 2


if __name__ == "__main__":
    sys.exit(main())
