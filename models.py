"""Unified LLM gateway: role-based routing across 4 providers with cost ledger.

Public surface:
  - Role / Provider enums
  - LLMResult dataclass (returned by every successful call)
  - call_llm(role, messages, **kwargs) -> LLMResult   <-- the only function the agent uses
  - get_ledger() / reset_ledger() / dump_ledger(path) for observability

Routing policy (cost-critical — see PLAN.md §3):
  - Gemini handles only quality work: code generation and LLM-as-reviewer.
  - Groq + Cerebras handle cheap parsing/ranking/analysis (Llama 3.1 8B family).
  - OpenRouter provides shadow code generation AND Gemini fallback, with a
    multi-model chain because individual free models get upstream-rate-limited.

Every attempt — success, fallback, failure — appends one row to the ledger.
A reviewer can grep the ledger to verify the routing rule is respected.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

load_dotenv()


# --------------------------------------------------------------------- enums

class Provider(StrEnum):
    GEMINI = "gemini"
    GROQ = "groq"
    OPENROUTER = "openrouter"
    CEREBRAS = "cerebras"


class Role(StrEnum):
    CODEGEN = "codegen"                # primary code diff generation
    SHADOW_CODEGEN = "shadow_codegen"  # parallel run for comparison / shadow testing
    REVIEW = "review"                  # LLM-as-reviewer over a generated diff
    RANK = "rank"                      # rerank retrieved chunks for a task
    PARSE = "parse"                    # parse lint / type errors into structured form
    ANALYZE = "analyze"                # analyze test failures & decide next step
    SUMMARIZE = "summarize"            # one-line snapshots of iteration state


# ----------------------------------------------------------------- pricing
# USD per 1M tokens (input, output). All four providers run on free tiers in this build,
# so REAL incurred cost is $0. These rates are the *paid-tier equivalent* — when a
# reviewer asks "what would 1M tasks/month cost?" the ledger has a defensible answer.
PRICING_PER_1M_TOK: dict[str, tuple[float, float]] = {
    # Gemini (using 2.0 Flash rates as proxy until 3-preview has public pricing)
    "gemini-3-flash-preview": (0.075, 0.30),
    # Groq published rates
    "llama-3.1-8b-instant": (0.05, 0.08),
    # OpenRouter free pool
    "qwen/qwen3-coder:free": (0.0, 0.0),
    "openai/gpt-oss-120b:free": (0.0, 0.0),
    "nousresearch/hermes-3-llama-3.1-405b:free": (0.0, 0.0),
    "qwen/qwen3-next-80b-a3b-instruct:free": (0.0, 0.0),
    # Cerebras published rates
    "llama3.1-8b": (0.10, 0.10),
}


# ------------------------------------------------------------------ routing
# Each role lists (provider, model) attempts in priority order. The first to succeed
# wins; failures cascade to the next entry. A request only fails if EVERY entry fails.
ROUTE: dict[Role, list[tuple[Provider, str]]] = {
    Role.CODEGEN: [
        (Provider.GEMINI, "gemini-3-flash-preview"),
        (Provider.OPENROUTER, "qwen/qwen3-coder:free"),
        (Provider.OPENROUTER, "openai/gpt-oss-120b:free"),
    ],
    Role.SHADOW_CODEGEN: [
        (Provider.OPENROUTER, "qwen/qwen3-coder:free"),
        (Provider.OPENROUTER, "openai/gpt-oss-120b:free"),
        (Provider.OPENROUTER, "nousresearch/hermes-3-llama-3.1-405b:free"),
    ],
    Role.REVIEW: [
        (Provider.GEMINI, "gemini-3-flash-preview"),
        (Provider.OPENROUTER, "openai/gpt-oss-120b:free"),
        # Last-resort: Cerebras Llama 3.1 8B. Less capable for nuanced review,
        # but reliably reachable when Gemini hits 10 RPM and OpenRouter is
        # rate-limited upstream. Better an okay verdict than no verdict.
        (Provider.CEREBRAS, "llama3.1-8b"),
    ],
    Role.RANK: [
        (Provider.GROQ, "llama-3.1-8b-instant"),
        (Provider.CEREBRAS, "llama3.1-8b"),
    ],
    Role.PARSE: [
        (Provider.GROQ, "llama-3.1-8b-instant"),
        (Provider.CEREBRAS, "llama3.1-8b"),
    ],
    Role.ANALYZE: [
        (Provider.GROQ, "llama-3.1-8b-instant"),
        (Provider.CEREBRAS, "llama3.1-8b"),
    ],
    Role.SUMMARIZE: [
        (Provider.CEREBRAS, "llama3.1-8b"),
        (Provider.GROQ, "llama-3.1-8b-instant"),
    ],
}


# ----------------------------------------------------------------- datatypes

@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str
    model: str
    role: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float
    ts: str
    finish_reason: str | None = None


@dataclass
class LedgerEntry:
    ts: str
    provider: str
    model: str
    role: str
    status: str               # "ok" | "fallback" | "fail"
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None


_LEDGER: list[LedgerEntry] = []
_LEDGER_LOCK = threading.Lock()  # Streamlit runs sessions in threads (Phase 6).


def _append_ledger(entry: LedgerEntry) -> None:
    with _LEDGER_LOCK:
        _LEDGER.append(entry)


def get_ledger() -> list[LedgerEntry]:
    with _LEDGER_LOCK:
        return list(_LEDGER)


def reset_ledger() -> None:
    with _LEDGER_LOCK:
        _LEDGER.clear()


def dump_ledger(path: str | Path) -> None:
    with _LEDGER_LOCK:
        snapshot = [asdict(e) for e in _LEDGER]
    Path(path).write_text(json.dumps(snapshot, indent=2), encoding="utf-8")


# --------------------------------------------------------------- helpers

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _cost(model: str, tokens_in: int, tokens_out: int) -> float:
    rate_in, rate_out = PRICING_PER_1M_TOK.get(model, (0.0, 0.0))
    return (tokens_in * rate_in + tokens_out * rate_out) / 1_000_000


def _require_key(env_var: str) -> str:
    key = os.getenv(env_var)
    if not key:
        raise RuntimeError(f"{env_var} not set in environment")
    return key


# ---------------------------------------------------------- provider impls

def _call_gemini(model: str, role: Role, messages: list[dict], **kw: Any) -> LLMResult:
    import google.generativeai as genai
    genai.configure(api_key=_require_key("GEMINI_API_KEY"))

    system_instruction = next(
        (m["content"] for m in messages if m.get("role") == "system"),
        None,
    )
    contents = [
        {
            "role": "user" if m["role"] == "user" else "model",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]

    gen_cfg: dict[str, Any] = {}
    if "max_tokens" in kw:
        gen_cfg["max_output_tokens"] = kw["max_tokens"]
    if "temperature" in kw:
        gen_cfg["temperature"] = kw["temperature"]
    if kw.get("json_mode"):
        gen_cfg["response_mime_type"] = "application/json"

    client = genai.GenerativeModel(model, system_instruction=system_instruction)
    t0 = time.perf_counter()
    resp = client.generate_content(contents, generation_config=gen_cfg or None)
    dt = (time.perf_counter() - t0) * 1000

    # `resp.text` raises ValueError if the response was blocked, truncated
    # mid-reasoning (MAX_TOKENS during thinking), or filtered by safety. Walk the
    # candidates manually so the fallback chain can take over cleanly.
    finish = None
    text = ""
    if resp.candidates:
        cand = resp.candidates[0]
        fr = getattr(cand, "finish_reason", None)
        finish = fr.name if hasattr(fr, "name") else (str(fr) if fr is not None else None)
        try:
            parts = cand.content.parts
            text = "".join(getattr(p, "text", "") or "" for p in parts).strip()
        except (AttributeError, IndexError):
            text = ""

    usage = getattr(resp, "usage_metadata", None)
    tokens_in = getattr(usage, "prompt_token_count", 0) or 0
    tokens_out = getattr(usage, "candidates_token_count", 0) or 0

    if not text:
        raise RuntimeError(
            f"Gemini returned empty content (finish_reason={finish}, "
            f"tokens_in={tokens_in}, tokens_out={tokens_out})"
        )

    return LLMResult(
        text=text,
        provider=Provider.GEMINI.value,
        model=model,
        role=role.value,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=_cost(model, tokens_in, tokens_out),
        latency_ms=dt,
        ts=_now_iso(),
        finish_reason=finish,
    )


def _call_openai_compatible(
    provider: Provider,
    base_url: str,
    api_key_env: str,
    model: str,
    role: Role,
    messages: list[dict],
    **kw: Any,
) -> LLMResult:
    from openai import OpenAI

    client = OpenAI(api_key=_require_key(api_key_env), base_url=base_url)

    params: dict[str, Any] = {"model": model, "messages": messages}
    if "max_tokens" in kw:
        params["max_tokens"] = kw["max_tokens"]
    if "temperature" in kw:
        params["temperature"] = kw["temperature"]
    if kw.get("json_mode"):
        params["response_format"] = {"type": "json_object"}

    t0 = time.perf_counter()
    resp = client.chat.completions.create(**params)
    dt = (time.perf_counter() - t0) * 1000

    # Some free-tier OpenAI-compatible providers (esp. OpenRouter when an upstream
    # 429s) return a 200 with no `choices`. Detect and raise so fallback kicks in.
    if not getattr(resp, "choices", None):
        raise RuntimeError(
            f"{provider.value} returned no choices (model={model}, "
            f"raw={getattr(resp, 'model_dump_json', lambda: str(resp))()[:200]})"
        )

    text = (resp.choices[0].message.content or "").strip()
    if not text:
        finish = resp.choices[0].finish_reason
        raise RuntimeError(
            f"{provider.value} returned empty content (model={model}, finish_reason={finish})"
        )

    usage = resp.usage
    tokens_in = usage.prompt_tokens if usage else 0
    tokens_out = usage.completion_tokens if usage else 0

    return LLMResult(
        text=text,
        provider=provider.value,
        model=model,
        role=role.value,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=_cost(model, tokens_in, tokens_out),
        latency_ms=dt,
        ts=_now_iso(),
        finish_reason=resp.choices[0].finish_reason,
    )


def _call_groq(model: str, role: Role, messages: list[dict], **kw: Any) -> LLMResult:
    return _call_openai_compatible(
        Provider.GROQ, "https://api.groq.com/openai/v1", "GROQ_API_KEY",
        model, role, messages, **kw,
    )


def _call_openrouter(model: str, role: Role, messages: list[dict], **kw: Any) -> LLMResult:
    return _call_openai_compatible(
        Provider.OPENROUTER, "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
        model, role, messages, **kw,
    )


def _call_cerebras(model: str, role: Role, messages: list[dict], **kw: Any) -> LLMResult:
    return _call_openai_compatible(
        Provider.CEREBRAS, "https://api.cerebras.ai/v1", "CEREBRAS_API_KEY",
        model, role, messages, **kw,
    )


_PROVIDER_FNS: dict[Provider, Callable[..., LLMResult]] = {
    Provider.GEMINI: _call_gemini,
    Provider.GROQ: _call_groq,
    Provider.OPENROUTER: _call_openrouter,
    Provider.CEREBRAS: _call_cerebras,
}


# ------------------------------------------------------------------- gateway

def call_llm(role: Role, messages: list[dict], **kwargs: Any) -> LLMResult:
    """Send a chat-completion request for the given role.

    Routes through ROUTE[role]; tries each (provider, model) in order. Logs every
    attempt to the module-level ledger. Returns the first successful LLMResult.
    Raises RuntimeError if every candidate fails.

    Supported kwargs (passed to providers if they accept them):
        max_tokens: int
        temperature: float
        json_mode: bool   (forces JSON response on providers that support it)
    """
    if role not in ROUTE:
        raise ValueError(f"No route configured for role={role}")

    candidates = ROUTE[role]
    last_exc: Exception | None = None

    for idx, (provider, model) in enumerate(candidates):
        is_fallback = idx > 0
        try:
            result = _PROVIDER_FNS[provider](model, role, messages, **kwargs)
            _append_ledger(LedgerEntry(
                ts=result.ts,
                provider=result.provider,
                model=result.model,
                role=result.role,
                status="fallback" if is_fallback else "ok",
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                cost_usd=result.cost_usd,
                latency_ms=result.latency_ms,
            ))
            return result
        except Exception as e:
            last_exc = e
            _append_ledger(LedgerEntry(
                ts=_now_iso(),
                provider=provider.value,
                model=model,
                role=role.value,
                status="fail",
                error=f"{type(e).__name__}: {str(e)[:240]}",
            ))
            continue

    raise RuntimeError(
        f"All {len(candidates)} provider attempts failed for role={role.value}"
    ) from last_exc


# ------------------------------------------------------------------- smoke

def _smoke() -> int:
    """Exercise every Role through call_llm() and dump the ledger.

    Done == 7 OKs, ledger has at least 7 entries, no Gemini calls for cheap roles.
    """
    print(f"Smoke-testing {len(Role)} roles through call_llm()...\n")
    msgs = [{"role": "user", "content": "Reply with exactly the word: pong"}]

    failures = 0
    for role in Role:
        try:
            r = call_llm(role, msgs, max_tokens=8, temperature=0.0)
            print(
                f"  [OK]   {role.value:<16} "
                f"{r.provider:<11} {r.model:<46} "
                f"{r.latency_ms:6.0f}ms  "
                f"in={r.tokens_in:<3} out={r.tokens_out:<3}  "
                f"reply={r.text[:24]!r}"
            )
        except Exception as e:
            failures += 1
            print(f"  [FAIL] {role.value:<16} {type(e).__name__}: {str(e)[:100]}")

    # Audit: confirm cost-critical routing rule (no Gemini for cheap roles).
    cheap_roles = {Role.RANK.value, Role.PARSE.value, Role.ANALYZE.value, Role.SUMMARIZE.value}
    bad = [e for e in _LEDGER if e.provider == Provider.GEMINI.value and e.role in cheap_roles and e.status != "fail"]
    if bad:
        print(f"\n  [AUDIT FAIL] Gemini was used for cheap roles: {[(e.role, e.model) for e in bad]}")
        failures += 1

    print(f"\nLedger ({len(_LEDGER)} entries):")
    for e in _LEDGER:
        marker = {"ok": "+", "fallback": ">", "fail": "x"}.get(e.status, "?")
        line = (
            f"  {marker} {e.provider:<11} {e.model:<46} "
            f"{e.role:<16} {e.status:<8} "
        )
        if e.status != "fail":
            line += f"{e.latency_ms:6.0f}ms  cost=${e.cost_usd:.6f}"
        else:
            line += f"err={(e.error or '')[:60]}"
        print(line)

    total_cost = sum(e.cost_usd for e in _LEDGER)
    print(f"\nTotal hypothetical cost (paid-tier equivalent): ${total_cost:.6f}")
    print(f"Total real cost (free tier):                    $0.000000")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(_smoke())
