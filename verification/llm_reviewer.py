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
Judge ONLY correctness, hallucinated imports, security, and convention violations.
Skip style preferences that don't affect correctness.

Output budget is tight. Follow these limits strictly:
- summary: <= 100 characters
- findings: AT MOST 3 entries, each message <= 120 characters
- No prose outside the JSON. No markdown fences. No reasoning prefix.

Schema:
{"verdict": "APPROVE"|"NEEDS_CHANGES"|"BLOCK", "blocking": true|false,
 "summary": "...", "findings": [{"severity": "info"|"warning"|"error",
 "file": "...", "line": <int|null>, "message": "..."}]}

Rules:
- BLOCK: diff is broken, hallucinates symbols, or has a security flaw. blocking=true.
- NEEDS_CHANGES: real problems but patch is salvageable. blocking=true.
- APPROVE: sensibly addresses the task with no obvious bugs. blocking=false."""


def _extract_json(text: str) -> dict | None:
    """Best-effort JSON-object extraction from model output.

    Handles every observed failure mode:
      1. Plain valid JSON  -> json.loads works directly.
      2. Markdown fences   -> ```json ... ``` stripped.
      3. Prose around JSON -> walk for the FIRST balanced {...} block.
      4. Truncated trailing -> tolerated; whatever balanced object we find wins.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    # Fast path: the whole thing is one JSON object.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Slow path: scan for the first balanced {...} substring.
    # This is robust to leading reasoning / trailing prose, AND only walks
    # forward so it stops at the first complete object rather than guessing
    # with the final `}` (which can belong to a nested or quoted brace).
    depth = 0
    start = -1
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                candidate = text[start : i + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    # try the next candidate, in case this one was malformed
                    start = -1
                    continue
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
            # 2048 because the reviewer can legitimately return 5-8 findings
            # plus a summary; observed truncation at 1024 on dirty samples that
            # produced valid JSON otherwise.
            max_tokens=2048,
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
        # Diagnostic: include provider, length, and TAIL of text (truncation
        # always shows up at the end, not the start). The 600-char head was
        # always parseable; we need to see where the JSON actually breaks.
        tail = result.text[-200:] if len(result.text) > 200 else result.text
        return VerifierResult(
            name="llm_reviewer", layer=Layer.REVIEW.value, passed=False,
            note=(f"non-JSON from {result.provider}/{result.model} "
                  f"(len={len(result.text)}); failing closed"),
            raw_output=f"... TAIL: {tail!r}",
        )

    verdict = str(data.get("verdict", "BLOCK")).upper()
    blocking = bool(data.get("blocking", verdict != "APPROVE"))
    summary = str(data.get("summary", ""))[:200]
    findings = data.get("findings") or []
    if not isinstance(findings, list):
        findings = []

    # BLOCK is always a hard fail regardless of blocking flag (defends against
    # the model producing the inconsistent {"verdict":"BLOCK","blocking":false}).
    # Otherwise trust `blocking` as the explicit gate.
    passed = verdict != "BLOCK" and not blocking
    return VerifierResult(
        name="llm_reviewer",
        layer=Layer.REVIEW.value,
        passed=passed,
        findings=findings,
        raw_output=result.text[:1500],
        note=f"verdict={verdict} blocking={blocking} — {summary}",
    )
