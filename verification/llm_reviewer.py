"""Layer 3 — LLM-as-reviewer.

A second LLM call (Gemini, separately from the one that wrote the code) reads
the diff with a "senior engineer reviewing a PR" persona and returns a strict
JSON verdict. This catches things the static layers can't:

  - hallucinated imports that happen to be syntactically valid
  - wrong semantics that pass tests because the test was thin
  - subtly insecure code (SSRF, eval, weak crypto)
  - convention drift from the surrounding file

The verdict is BLOCK / NEEDS_CHANGES / APPROVE with `blocking: bool`. Only
`blocking=True` flips `passed` to False — non-blocking comments are surfaced
in `findings` for the agent to consider on the next iteration but don't loop.
"""
from __future__ import annotations

import json
import re

from models import Role, call_llm

from .registry import Layer, VerificationContext, VerifierResult, verifier


_REVIEWER_SYSTEM = """You are a senior Python engineer doing a code review.
You receive a TASK description and a DIFF (or full new file content).
Judge ONLY: correctness, hallucinated imports, security, conventions.
Do NOT comment on style preferences that don't affect correctness.

Respond in EXACTLY this JSON shape (no prose, no markdown fences):
{
  "verdict": "APPROVE" | "NEEDS_CHANGES" | "BLOCK",
  "blocking": true | false,
  "summary": "<one short sentence>",
  "findings": [
    {"severity": "info"|"warning"|"error", "file": "...", "line": <int|null>, "message": "..."}
  ]
}

Rules:
- "BLOCK" when the diff is broken, hallucinates symbols, or introduces a security flaw.
  Set blocking=true.
- "NEEDS_CHANGES" when there are real problems but the patch is salvageable
  (e.g., missing edge case, wrong error type). Set blocking=true.
- "APPROVE" when the diff sensibly addresses the task without obvious bugs.
  Set blocking=false. Optional findings allowed for info-level notes."""


def _extract_json(text: str) -> dict | None:
    """Reviewer responses sometimes arrive in ```json fences even with json_mode."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last > first:
            try:
                obj = json.loads(text[first : last + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


@verifier("llm_reviewer", Layer.REVIEW, "Gemini-as-reviewer over the diff (strict JSON verdict)")
def llm_review(ctx: VerificationContext) -> VerifierResult:
    if not ctx.diff:
        return VerifierResult(
            name="llm_reviewer", layer=Layer.REVIEW.value, passed=True,
            skipped=True, note="no diff in context",
        )

    user_prompt = (
        f"TASK:\n{ctx.task_description or '(no task description)'}\n\n"
        f"DIFF (or full new file content):\n```\n{ctx.diff[:6000]}\n```\n\n"
        f"Return the JSON verdict now."
    )

    try:
        result = call_llm(
            Role.REVIEW,
            [
                {"role": "system", "content": _REVIEWER_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1024,
            temperature=0.0,
            json_mode=True,
        )
    except Exception as e:
        return VerifierResult(
            name="llm_reviewer", layer=Layer.REVIEW.value, passed=False,
            note=f"reviewer call failed: {type(e).__name__}: {e}",
        )

    data = _extract_json(result.text)
    if data is None:
        return VerifierResult(
            name="llm_reviewer", layer=Layer.REVIEW.value, passed=False,
            note="reviewer returned non-JSON; failing closed",
            raw_output=result.text[:600],
        )

    verdict = str(data.get("verdict", "BLOCK")).upper()
    blocking = bool(data.get("blocking", verdict != "APPROVE"))
    summary = str(data.get("summary", ""))[:200]
    findings = data.get("findings") or []
    if not isinstance(findings, list):
        findings = []

    passed = (verdict == "APPROVE") or not blocking
    return VerifierResult(
        name="llm_reviewer",
        layer=Layer.REVIEW.value,
        passed=passed,
        findings=findings,
        raw_output=result.text[:1500],
        note=f"verdict={verdict} blocking={blocking} — {summary}",
    )
