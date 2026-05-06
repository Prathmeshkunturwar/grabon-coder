"""Discoverable verifier registry.

Verifiers live in sibling modules and self-register via the @verifier decorator.
The agent's `verify` node calls `discover_verifiers()` (which imports every
module in this package, triggering registration), then iterates the registry
in `Layer` order.

Why a registry instead of hardcoded calls in the verify node:
  - Adding a 4th verifier (e.g., bandit security scan, doc8 docstring linter)
    is one new file with one decorator. The agent picks it up automatically.
  - The deep-dive interviewer can ask "add a new verifier on the spot" — the
    answer is "create a new file, ~10 lines, no agent code touched."
  - Each layer can be enabled/disabled per task type (e.g., docstring-only
    tasks can skip pytest).

Public surface:
    Layer (enum)               — STATIC, TESTS, REVIEW
    VerifierResult (dataclass) — what every verifier returns
    VerificationContext         — what every verifier receives
    @verifier(name, layer, ...) — registration decorator
    discover_verifiers()        — imports siblings + returns sorted list
    run_all(ctx)                — runs every registered verifier in layer order
"""
from __future__ import annotations

import importlib
import sys
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable


class Layer(StrEnum):
    """Verifiers run in this order. Earlier layers fail fast (cheaper).

    STATIC  — sub-second deterministic checks (ruff, mypy, ast.parse)
    TESTS   — execute the existing test suite, possibly modified
    REVIEW  — LLM-based judgment on intent, security, conventions
    """
    STATIC = "static"
    TESTS = "tests"
    REVIEW = "review"


_LAYER_ORDER: dict[str, int] = {
    Layer.STATIC.value: 0,
    Layer.TESTS.value: 1,
    Layer.REVIEW.value: 2,
}


@dataclass
class VerifierResult:
    name: str                    # verifier identifier ("ruff", "mypy", "pytest", ...)
    layer: str                   # value of Layer enum
    passed: bool
    findings: list[dict[str, Any]] = field(default_factory=list)
    raw_output: str = ""         # captured stdout/stderr or LLM raw text — for debug
    duration_ms: float = 0.0
    note: str = ""               # human-readable summary (e.g. "skipped: no diff")
    skipped: bool = False        # passed=True + skipped=True == "n/a, didn't run"


@dataclass
class VerificationContext:
    """Everything a verifier might need to make a pass/fail decision."""
    target_file: Path | None     # the .py file the agent (re)wrote — None for multi-file
    project_root: Path           # repo root containing the target (e.g. ./httpx)
    diff: str = ""               # unified diff or full new content; freeform
    task_description: str = ""   # the natural-language task the agent is solving
    timeout_s: float = 60.0      # per-verifier wall clock cap


@dataclass
class _Entry:
    name: str
    layer: str
    fn: Callable[[VerificationContext], VerifierResult]
    description: str


_REGISTRY: dict[str, _Entry] = {}


def verifier(
    name: str,
    layer: Layer | str,
    description: str = "",
) -> Callable[[Callable], Callable]:
    """Register `fn` as a verifier under `name` in the given `layer`.

    The decorated function must accept a single VerificationContext and return
    a VerifierResult. Re-registering the same name overwrites (useful for tests).
    """
    layer_value = layer.value if isinstance(layer, Layer) else str(layer)
    if layer_value not in _LAYER_ORDER:
        raise ValueError(f"unknown layer {layer_value!r}; expected one of {list(_LAYER_ORDER)}")

    def deco(fn: Callable[[VerificationContext], VerifierResult]) -> Callable:
        _REGISTRY[name] = _Entry(name=name, layer=layer_value, fn=fn, description=description)
        return fn

    return deco


def _import_siblings() -> None:
    """Import every .py file in this package (except __init__ and registry)
    to trigger @verifier registrations. Idempotent."""
    pkg_dir = Path(__file__).resolve().parent
    for py in sorted(pkg_dir.glob("*.py")):
        if py.name in ("__init__.py", "registry.py", "__main__.py"):
            continue
        mod_name = f"{__package__}.{py.stem}"
        if mod_name in sys.modules:
            continue
        importlib.import_module(mod_name)


def discover_verifiers() -> list[_Entry]:
    """Return all registered verifiers, sorted by layer order then name."""
    _import_siblings()
    return sorted(
        _REGISTRY.values(),
        key=lambda e: (_LAYER_ORDER[e.layer], e.name),
    )


def run_all(ctx: VerificationContext, stop_on_fail: bool = True) -> list[VerifierResult]:
    """Execute every registered verifier in layer order against `ctx`.

    With `stop_on_fail` (default), short-circuit on the first non-skipped
    failure. The agent's verify node wants this: if ruff fails, no point
    running pytest yet. Set False for a full audit.
    """
    results: list[VerifierResult] = []
    for entry in discover_verifiers():
        t0 = time.perf_counter()
        try:
            res = entry.fn(ctx)
        except Exception as e:
            res = VerifierResult(
                name=entry.name,
                layer=entry.layer,
                passed=False,
                note=f"verifier raised: {type(e).__name__}: {e}",
                raw_output=str(e)[:600],
            )
        # Always overwrite duration; verifiers may not have set it themselves.
        if res.duration_ms == 0.0:
            res.duration_ms = (time.perf_counter() - t0) * 1000
        results.append(res)
        if stop_on_fail and not res.passed and not res.skipped:
            break
    return results


# Convenience for verifiers that need to run subprocesses without inheriting
# the parent's redirected stdout (Streamlit / pytest fixtures).
def quiet_subprocess_kwargs() -> dict[str, Any]:
    return {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace"}
