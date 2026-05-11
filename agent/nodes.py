"""LangGraph node functions for the coding agent.

Nodes: retrieve → generate → verify → analyze_failure → done
Each node receives the full AgentState and returns a dict of updates.

Key optimizations over the naive version:
  - Pre-flight impossibility check (Groq, ~0.5s) before wasting a Gemini call
  - Diff is parsed to extract actual target files for targeted verification
  - analyze_failure prompt is aggressive about detecting impossible tasks
  - Max iterations reduced to 3 for faster convergence
"""
import os
import re
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from agent.state import AgentState
from retriever import top_k
from models import Role, call_llm
from verification.registry import VerificationContext, run_all
from verification.llm_reviewer import _extract_json   # robust balanced-brace JSON parser

HTTPX_ROOT = Path("httpx").resolve()


# ------------------------------------------------------------------ helpers

def _extract_target_files_from_diff(diff: str) -> list[Path]:
    """Parse unified diff headers to find which files are being modified."""
    patterns = [
        re.compile(r"^[-+]{3}\s+[ab]/(.+\.py)", re.MULTILINE),
        re.compile(r"^diff\s+--git\s+a/(.+\.py)", re.MULTILINE),
        re.compile(r"^---\s+(.+\.py)", re.MULTILINE),
        re.compile(r"^\+\+\+\s+(.+\.py)", re.MULTILINE),
    ]
    files: set[str] = set()
    for pat in patterns:
        for m in pat.finditer(diff):
            f = m.group(1).strip()
            if f != "/dev/null":
                files.add(f)
    # The model's diff paths start with "httpx/..." (the package), but we run
    # `git apply` from inside HTTPX_ROOT (the cloned repo). So the path
    # resolves naturally: HTTPX_ROOT/httpx/_client.py → real file.
    return [HTTPX_ROOT / f for f in files if f]


# --- Edit-block parser ---------------------------------------------------
# LLMs are notoriously bad at producing valid unified diffs (line counts,
# context drift). Industry-standard coding agents (aider, sweep, openhands)
# all use literal SEARCH/REPLACE blocks for this reason: the model only has
# to reproduce the exact text it wants to change, not count lines.

_EDIT_BLOCK_RE = re.compile(
    r"<<<EDIT>>>\s*\n"
    r"file:\s*(?P<file>.+?)\n"
    r"<<<SEARCH>>>\s*\n"
    r"(?P<search>.*?)"
    r"<<<REPLACE>>>\s*\n"
    r"(?P<replace>.*?)"
    r"<<<END>>>",
    re.DOTALL,
)


def _parse_edit_blocks(text: str) -> list[dict]:
    """Parse <<<EDIT>>>...<<<END>>> blocks from the model output."""
    return [
        {
            "file": m.group("file").strip(),
            "search": m.group("search").rstrip("\n"),
            "replace": m.group("replace").rstrip("\n"),
        }
        for m in _EDIT_BLOCK_RE.finditer(text)
    ]


def _apply_search_replace(content: str, search: str, replace: str) -> str | None:
    """Do a single SEARCH→REPLACE substitution, tolerant of common LLM whitespace errors.

    Strategy, increasingly lenient:
      1. Literal substring match.
      2. Empty SEARCH → append REPLACE at end of file.
      3. Indent-shift: try indenting SEARCH (and REPLACE in lock-step) by 0–8
         leading spaces. Catches the common "model dropped method indentation"
         failure mode where SEARCH starts with `def foo(` but the file has
         `    def foo(`.
      4. Whitespace-collapsed regex match (within-run-of-whitespace tolerance).
    Returns the new file content, or None if no match found.
    """
    if not search:
        # Empty SEARCH = append at end.
        return content.rstrip() + "\n" + replace + "\n"

    # 1. Literal
    if search in content:
        return content.replace(search, replace, 1)

    # 3. Try shifting indent. We add the same prefix to every non-empty line
    #    of both SEARCH and REPLACE so the relative indentation is preserved.
    def _indent_block(block: str, prefix: str) -> str:
        return "\n".join(
            prefix + ln if ln.strip() else ln
            for ln in block.split("\n")
        )

    for prefix in ("    ", "        ", "  ", "      ", "\t"):
        shifted_search = _indent_block(search, prefix)
        if shifted_search in content:
            shifted_replace = _indent_block(replace, prefix)
            return content.replace(shifted_search, shifted_replace, 1)

    # 4. Whitespace-tolerant regex. Collapse any whitespace run in SEARCH
    #    to `\s+` so we tolerate tabs/space mixes and line-ending variance.
    parts = re.split(r"\s+", search.strip())
    if parts:
        pattern = r"\s+".join(re.escape(p) for p in parts)
        m = re.search(pattern, content)
        if m:
            return content[: m.start()] + replace + content[m.end():]

    return None


def _apply_edits(text: str) -> tuple[bool, str, list[Path]]:
    """Try edit-blocks first; fall back to git apply for unified-diff output.

    Returns (applied, error_message, modified_files). On success, callers must
    invoke `_revert_httpx()` in a finally block to restore the working tree.
    """
    if not text.strip():
        return False, "empty output from generator", []

    # Strip markdown fences in case the model wrapped output despite instructions.
    body = text.strip()
    if body.startswith("```"):
        body = re.sub(r"^```[\w]*\s*\n?", "", body)
        body = re.sub(r"\n?```\s*$", "", body)

    # --- Attempt 1: edit-block format (preferred) -----------------------
    blocks = _parse_edit_blocks(body)
    if blocks:
        modified: set[Path] = set()
        for b in blocks:
            file_rel = b["file"]
            # Normalise: model may emit "httpx/_client.py" or "a/httpx/_client.py".
            file_rel = re.sub(r"^[ab]/", "", file_rel)
            target = HTTPX_ROOT / file_rel
            if not target.exists():
                return False, f"edit-block target file not found: {file_rel}", list(modified)

            content = target.read_text(encoding="utf-8")
            search = b["search"]
            replace = b["replace"]

            new_content = _apply_search_replace(content, search, replace)
            if new_content is None:
                return False, (
                    f"SEARCH block not found in {file_rel}. "
                    f"First 80 chars: {search[:80]!r}"
                ), list(modified)

            target.write_text(new_content, encoding="utf-8")
            modified.add(target)
        return True, "", list(modified)

    # --- Attempt 2: unified-diff fallback (legacy / model deviation) ----
    target_files = _extract_target_files_from_diff(body)
    attempts = [
        ["git", "apply", "--3way", "--whitespace=fix", "-p1", "-"],
        ["git", "apply", "--3way", "--recount", "--ignore-whitespace",
         "--inaccurate-eof", "-p1", "-"],
        ["git", "apply", "--3way", "--recount", "--ignore-whitespace",
         "--inaccurate-eof", "-p0", "-"],
    ]
    last_err = ""
    for cmd in attempts:
        proc = subprocess.run(
            cmd, input=body, cwd=str(HTTPX_ROOT),
            capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=15,
        )
        if proc.returncode == 0:
            return True, "", target_files
        last_err = (proc.stderr or proc.stdout or "")[:500]
        subprocess.run(["git", "checkout", "--", "."], cwd=str(HTTPX_ROOT),
                       capture_output=True, timeout=10)

    return False, (
        "no <<<EDIT>>> blocks parsed AND git apply fallback failed: " + last_err[:300]
    ), target_files


# Back-compat: older code references _apply_diff_sandbox.
_apply_diff_sandbox = _apply_edits


def _revert_httpx() -> None:
    """Restore HTTPX_ROOT working tree to the committed state.

    Idempotent. Always called in a finally block around verifier runs so a
    crash mid-verification can't poison the next iteration's view of the code.
    """
    try:
        subprocess.run(
            ["git", "checkout", "--", "."],
            cwd=str(HTTPX_ROOT), capture_output=True, timeout=10,
        )
        subprocess.run(
            ["git", "clean", "-fd", "--quiet"],
            cwd=str(HTTPX_ROOT), capture_output=True, timeout=10,
        )
    except Exception:
        # Best-effort revert. If this fails, the next iteration will see the
        # corrupted tree, but at least we don't crash here.
        pass


def _preflight_impossibility_check(task: str, chunks: list[dict]) -> dict | None:
    """Fast Groq check: is this task fundamentally impossible given the codebase?
    
    Returns None if the task is feasible, or a dict with status/failure_context
    if the task is impossible. Takes ~0.5s via Groq.
    
    Only triggers on very specific destructive phrases to avoid false positives.
    """
    # Very strict multi-word phrases — single words like "silently" are too broad
    red_flags = [
        "swallow all exceptions",
        "silently swallow",
        "ignore all exceptions",
        "suppress all exceptions",
        "never raise exception",
        "catch all exceptions and return none",
        "remove all error handling",
        "disable all exceptions",
    ]
    task_lower = task.lower()
    if not any(flag in task_lower for flag in red_flags):
        return None  # Task looks normal — skip the check entirely

    chunk_preview = "\n".join(
        f"- {c['file']}::{c['name']} ({c['kind']}): {c['text'][:150]}"
        for c in chunks[:5]
    )

    system = (
        "You are a neutral code feasibility analyzer. Given a TASK and codebase context, "
        "determine if the task is fundamentally IMPOSSIBLE because it would contradict "
        "the existing test suite's assertions. Only say impossible if tests explicitly "
        "assert the OPPOSITE behavior. Return ONLY JSON: "
        "{\"impossible\": true/false, \"reason\": \"...\"}"
    )
    user = (
        f"TASK: {task}\n\n"
        f"CODEBASE CONTEXT:\n{chunk_preview}\n\n"
        f"Would implementing this task cause the existing test suite to fail "
        f"because tests explicitly assert the opposite behavior? Return JSON."
    )

    try:
        res = call_llm(Role.PARSE, [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ], max_tokens=200, temperature=0.0, json_mode=True)
        # Use the robust extractor — naive json.loads dies on markdown fences
        # or any prose prefix that some providers emit despite json_mode.
        data = _extract_json(res.text) or {}
        if data.get("impossible"):
            return {
                "status": "impossible",
                "failure_context": data.get("reason", "Task contradicts existing test suite."),
                "next_node": "done",
            }
    except Exception:
        pass  # If preflight fails, proceed normally

    return None


# -------------------------------------------------------------------- nodes

def retrieve(state: AgentState) -> dict:
    """Retrieve relevant code chunks from ChromaDB.
    
    On re-entry from analyze_failure, widens k and adds error context to query.
    """
    k = 5
    query = state["task"]
    include_tests = False

    if state["iteration"] > 1 and state.get("failure_context"):
        k = 10
        query = f"Task: {state['task']}\nError: {state['failure_context']}"
        if "test" in state["failure_context"].lower() or "pytest" in state["failure_context"].lower():
            include_tests = True

    chunks_raw = top_k(query, k=k, include_tests=include_tests)
    chunks = [asdict(c) for c in chunks_raw]

    # --- Pre-flight impossibility check (only on iteration 1, ~0.5s via Groq) ---
    if state["iteration"] == 1:
        verdict = _preflight_impossibility_check(state["task"], chunks)
        if verdict:
            return {**verdict, "chunks": chunks}

    return {"chunks": chunks, "next_node": "generate", "status": "generate"}


def generate(state: AgentState) -> dict:
    """Generate edit-block instructions using the primary codegen model (Gemini)."""
    # If preflight already marked this as impossible, skip generation entirely
    if state.get("status") == "impossible":
        return {"diff": "", "next_node": "done"}

    task = state["task"]
    chunks = state["chunks"]
    failure_context = state.get("failure_context", "")

    chunk_text = "\n\n".join(
        f"--- {c['file']} L{c['start_line']}-L{c['end_line']} ---\n{c['text']}"
        for c in chunks
    )

    system = (
        "You are a senior Python developer modifying the httpx library.\n\n"
        "OUTPUT FORMAT (critical): one or more SEARCH/REPLACE edit blocks.\n"
        "We deliberately use this format instead of unified diffs because LLMs\n"
        "consistently mis-count diff line numbers — search/replace just needs\n"
        "the exact text you want to change.\n\n"
        "Block syntax (use EXACTLY these markers, no markdown fences, no prose):\n"
        "<<<EDIT>>>\n"
        "file: httpx/<path>.py\n"
        "<<<SEARCH>>>\n"
        "<the EXACT existing text — copy from the CONTEXT below, every space\n"
        "and newline must match the source file byte-for-byte>\n"
        "<<<REPLACE>>>\n"
        "<the NEW text that should replace it>\n"
        "<<<END>>>\n\n"
        "Rules:\n"
        "  - SEARCH must appear EXACTLY ONCE in the target file. If your search\n"
        "    text is ambiguous, include more surrounding context.\n"
        "  - CRITICAL: copy the LEADING WHITESPACE of every line exactly from the\n"
        "    CONTEXT. For a method inside a class, lines start with 4 spaces.\n"
        "    Do NOT strip indentation when copying.\n"
        "  - You can emit multiple <<<EDIT>>> blocks (each for any file).\n"
        "  - Empty SEARCH means 'append REPLACE at the end of the file'.\n"
        "  - Use SPACES for indentation, never tabs.\n"
        "  - Do NOT wrap the output in ``` fences. Output ONLY edit blocks.\n\n"
        "EXAMPLE of a valid output:\n"
        "<<<EDIT>>>\n"
        "file: httpx/_client.py\n"
        "<<<SEARCH>>>\n"
        "    ) -> Response:\n"
        "        \"\"\"\n"
        "        Send a request.\n\n"
        "        **Parameters**: See `httpx.request`.\n"
        "        \"\"\"\n"
        "<<<REPLACE>>>\n"
        "    ) -> Response:\n"
        "        \"\"\"\n"
        "        Send a prepared Request and return the server's Response.\n\n"
        "        :param request: the prepared Request to send.\n"
        "        :returns: the Response.\n"
        "        \"\"\"\n"
        "<<<END>>>\n"
    )

    user = f"TASK:\n{task}\n\nCONTEXT:\n{chunk_text}"
    if failure_context:
        user += (
            f"\n\nPREVIOUS FAILURE:\n{failure_context}\n\n"
            f"Please fix the issues from the previous attempt. "
            f"Common causes: SEARCH text didn't match the file byte-for-byte "
            f"(check spaces, newlines), or the search text appeared 0 or "
            f"multiple times in the file (need more surrounding context)."
        )

    res = call_llm(Role.CODEGEN, [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ], temperature=0.2, max_tokens=2048)

    # Optional shadow codegen (only when env var is set, e.g. during demo)
    if os.getenv("SHADOW_CODEGEN") == "1":
        try:
            call_llm(Role.SHADOW_CODEGEN, [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ], temperature=0.2, max_tokens=2048)
        except Exception:
            pass

    return {"diff": res.text, "next_node": "verify", "status": "verify"}


def verify(state: AgentState) -> dict:
    """Apply the diff to the httpx working tree, then run all 4 verifiers.

    Flow:
      1. git apply the diff (with -3way, several strip levels).
      2. If apply fails, that IS a verification failure (synthesize a result).
      3. If apply succeeds, run the verifier registry against the first
         modified file. The LLM reviewer always runs on the diff text.
      4. Always revert the working tree in a finally block, even on crash —
         the next iteration must see the original code.
    """
    if state.get("status") == "impossible":
        return {"verification_results": [], "next_node": "done"}

    diff = state["diff"]

    applied, apply_err, modified = _apply_diff_sandbox(diff)
    if not applied:
        # Apply failure IS a verification failure — synthesize a structured
        # result so analyze_failure has something concrete to reason over.
        synthetic = [{
            "name": "apply_diff",
            "layer": "static",
            "passed": False,
            "skipped": False,
            "findings": [],
            "raw_output": apply_err[:600],
            "duration_ms": 0.0,
            "note": f"git apply failed: {apply_err[:160]}",
        }]
        return {
            "verification_results": synthetic,
            "next_node": "analyze_failure",
            "status": "analyze_failure",
        }

    try:
        target = modified[0] if modified else None
        ctx = VerificationContext(
            target_file=target,
            project_root=HTTPX_ROOT,
            diff=diff,
            task_description=state["task"],
            # 90s: httpx's per-area test suites (~165 tests in tests/client/)
            # take ~21s when green; we need headroom for network/setup variance
            # and the occasional slow async test.
            timeout_s=90.0,
        )
        results_raw = run_all(ctx, stop_on_fail=True)
        results = [asdict(r) for r in results_raw]
    finally:
        _revert_httpx()

    passed_all = all(r["passed"] or r["skipped"] for r in results)
    # Reject all-skip outcomes — that's the old bug. At least one active
    # verifier must have passed for us to call it "done".
    any_active_pass = any(r["passed"] and not r["skipped"] for r in results)

    if passed_all and any_active_pass:
        return {
            "verification_results": results,
            "next_node": "done",
            "status": "done",
        }
    return {
        "verification_results": results,
        "next_node": "analyze_failure",
        "status": "analyze_failure",
    }


def analyze_failure(state: AgentState) -> dict:
    """Parse verification failures and decide: retry, or halt as impossible/exhausted.
    
    The prompt is deliberately aggressive about detecting impossible tasks to
    avoid burning 5 iterations on tasks that fundamentally contradict the test suite.
    """
    results = state["verification_results"]
    failed = [r for r in results if not r["passed"] and not r.get("skipped")]

    if not failed:
        return {"next_node": "done", "status": "done"}

    # Truncate raw output to keep prompt small and Groq fast
    for f in failed:
        if "raw_output" in f and len(f.get("raw_output", "")) > 500:
            f["raw_output"] = f["raw_output"][:500] + "...(truncated)"

    f_str = json.dumps(failed, default=str)

    system = (
        "You are a senior error analyst for an AI coding agent working on the httpx library. "
        "The agent tried to modify the codebase but verification failed.\n\n"
        "You MUST return ONLY a JSON object with exactly these fields:\n"
        '{"classification": "impossible"|"needs_more_context"|"transient", "summary": "..."}\n\n'
        "Classification rules (follow strictly):\n"
        "- 'impossible': The task INHERENTLY contradicts the library's design, test suite, or API contract. "
        "Examples: silently swallowing exceptions in a library that explicitly tests for exception raising, "
        "removing error handling that tests assert must exist. If >3 tests fail on the SAME conceptual issue, "
        "it's likely impossible.\n"
        "- 'transient': A fixable issue like a syntax error, wrong import, or minor logic bug.\n"
        "- 'needs_more_context': The agent needs different code chunks to make the right change.\n\n"
        "Be AGGRESSIVE about classifying as 'impossible'. It saves budget."
    )
    user = f"TASK:\n{state['task']}\n\nITERATION: {state['iteration']} of {state['max_iterations']}\n\nFAILED VERIFICATIONS:\n{f_str}"

    try:
        res = call_llm(Role.ANALYZE, [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ], max_tokens=300, temperature=0.0, json_mode=True)

        # Robust extractor handles fences AND prose prefix AND truncation.
        data = _extract_json(res.text) or {
            "classification": "needs_more_context",
            "summary": "Analyzer returned unparseable response.",
        }
    except Exception as e:
        data = {"classification": "needs_more_context", "summary": f"Parse error: {e}"}

    cls = data.get("classification", "needs_more_context")
    summary = data.get("summary", "Verification failed.")

    if cls == "impossible":
        return {"status": "impossible", "failure_context": summary, "next_node": "done"}

    if state["iteration"] >= state["max_iterations"]:
        return {
            "status": "iter_exhausted",
            "failure_context": f"Max iterations reached. {summary}",
            "next_node": "done",
        }

    return {
        "status": "retrieve",
        "failure_context": summary,
        "next_node": "retrieve",
        "iteration": state["iteration"] + 1,
    }


def done(state: AgentState) -> dict:
    """Terminal node — preserves impossible/iter_exhausted status."""
    if state.get("status") not in ["impossible", "iter_exhausted"]:
        return {"status": "done"}
    return {}
