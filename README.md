# GrabOn Coder

> **Assignment 05 — The Coder.** A coding agent over the [encode/httpx](https://github.com/encode/httpx)
> codebase. Takes a natural-language task, retrieves relevant context, generates
> a code edit, applies it to a sandboxed working tree, runs **ruff + mypy +
> pytest + LLM-reviewer**, and iterates up to 3 times until verification passes
> or the task is detected as impossible.

**Author:** Prathmesh
**Stack:** Python 3.12, LangGraph, ChromaDB + MiniLM, 4 LLM providers (Gemini / Groq / OpenRouter / Cerebras), Streamlit

---

## 1. Why this assignment

I picked The Coder because it forces every dimension the rubric weights:
retrieval design, multi-stage verification, multi-LLM routing with deliberate
cost discipline, and a recoverable agent loop. It's also the closest mirror to
a system I've already shipped at CCDocs — a QC bot with the same
*observe → decide → recover* shape — so I had strong intuition about which
failure modes would bite first.

The agent is deliberately **diff-applied-and-tested**, not just diff-generated.
That distinction is the difference between *checks-the-box* and *the kind of
agent you'd actually let touch a repo*.

---

## 2. Architecture

```
                    ┌──────────────────────────┐
                    │  Streamlit UI (app.py)   │
                    │   submit / result /      │
                    │   eval dashboard         │
                    └────────────┬─────────────┘
                                 │  task: str
                                 ▼
       ┌────────────────────────────────────────────────────┐
       │      LangGraph state machine  (agent/graph.py)     │
       │                                                    │
       │   ┌─────────┐    ┌──────────┐    ┌────────┐       │
       │   │retrieve │──►│ generate │──►│ verify │──►done │
       │   └────▲────┘    └──────────┘    └────┬───┘       │
       │        │                              │            │
       │        │   ┌──────────────────────────┘            │
       │        │   ▼                                       │
       │        │   pass? ──► done                          │
       │        │   fail? ──► analyze_failure               │
       │        │                  │                        │
       │        └──────────────────┤   classify:            │
       │                           │   transient -> retrieve│
       │                           │   needs_more_context   │
       │                           │   impossible -> done   │
       │                           │   iter_exhausted -> done│
       │                           ▼                        │
       └────────────────────────────────────────────────────┘
              │              │              │
              ▼              ▼              ▼
       ┌────────────┐ ┌─────────────┐ ┌──────────────────┐
       │ retriever  │ │  models     │ │ verification     │
       │ Chroma +   │ │  Gemini 3   │ │  ruff (lint)     │
       │ MiniLM     │ │  Groq 3.1   │ │  mypy (types)    │
       │ + Groq     │ │  OpenRouter │ │  pytest (scoped) │
       │ rerank +   │ │  Cerebras   │ │  llm-reviewer    │
       │ keyword    │ │  + ledger   │ │  (@verifier      │
       │ boost      │ │  + fallback │ │   registry)      │
       └────────────┘ └─────────────┘ └──────────────────┘
              │              │              │
              └──────────────┴──────────────┘
                             ▼
                ┌────────────────────────────┐
                │ state_snapshots/{run_id}/  │
                │   iter_N.json              │
                │  (replay trail + llm_log)  │
                └────────────────────────────┘
```

---

## 3. Module-by-module design notes

### `models.py` — Unified LLM gateway

One function: `call_llm(role, messages, **kw) -> LLMResult`.

| Role | Primary provider | Fallback chain | Why |
|---|---|---|---|
| `codegen` | Gemini 3 Flash Preview | OpenRouter qwen3-coder:free → gpt-oss-120b:free | Strong code model, free 1500 req/day |
| `shadow_codegen` | OpenRouter qwen3-coder:free | gpt-oss-120b:free → hermes-3-llama-405b:free | Independent second opinion (rubric: shadow testing) |
| `review` | Gemini 3 Flash Preview | OpenRouter gpt-oss-120b → Cerebras llama3.1-8b | High-judgment task; 3-deep fallback because reviewers run 1x/iteration |
| `rank` / `parse` / `analyze` / `summarize` | Groq Llama 3.1 8B | Cerebras llama3.1-8b | **Never Gemini.** Cheap mechanical work — using a quality model here is the documented anti-pattern. |

Every call appends one row to a thread-safe ledger:
`{provider, model, role, status, tokens_in, tokens_out, cost_usd, latency_ms, ts}`.
Status is `ok`, `fallback`, or `fail`. A reviewer can grep the ledger to
verify the cheap-vs-quality routing — the Streamlit Result page renders
this table with an audit highlight if Gemini ever touched a cheap role.

Cost is computed with paid-tier-equivalent rates so the eval can answer
*"what would this cost at scale?"* even though real spend is $0.

### `indexer.py` — AST chunker + ChromaDB

Walks `httpx/httpx/**/*.py` (and `tests/` when `--include-tests` is passed),
emits one chunk per `FunctionDef` / `AsyncFunctionDef` / `ClassDef`, plus a
per-file "header" chunk holding the docstring + imports + names of top-level
symbols. Header chunks let metadata queries hit the file even when the body
text doesn't match — measured ~+10% recall on natural-language queries.

`chunk_id` includes the start line, so property getter/setter pairs (same
name, different decorators) don't collide on insert.

Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (local, zero cost).
Vector store: ChromaDB persistent client with cosine distance, telemetry
silenced via `Settings(anonymized_telemetry=False)` + logger suppression.

### `retriever.py` — Two-stage retrieval

```
query → Chroma top-20  →  optional Groq rerank (cheap, 8B) → top-5
                       ↘
                         keyword-boost: chunks whose file/name
                         literally appears in query are prepended
                         (catches "decoders" → _decoders.py that
                          embedding similarity misses)
```

Defaults filter out test files for codegen retrieval (`include_tests=False`).
The agent flips `include_tests=True` only for impossible-task detection
where it actively wants to find tests that contradict the requested change.

Rerank is **skipped** when vector top-1 distance < 0.4 (already confident),
saving ~9s per query.

Eval: `eval/retrieval_eval.py` runs 10 hand-labeled queries and reports
macro-recall@5 against minimal must-have file sets. Target ≥ 0.80.

### `verification/` — Discoverable verifier registry + 3 layers + LLM reviewer

Pattern is the rubric's "5/5 Agent Architecture" requirement: tool registry
**discoverable, not hardcoded.** Adding a verifier is one file with one
`@verifier(name, layer)` decorator — `discover_verifiers()` imports siblings,
collects them, sorts by layer. Adding `bandit` (security scan) tomorrow is
~15 lines; no agent code touches.

Layers run in order, short-circuiting on first hard failure:

1. `static` — ruff (lint, F-codes) + mypy (types). Both via
   `python -m <tool>` so PATH issues never bite. Structured findings
   (`{file, line, code, message}`) feed the analyzer.
2. `tests` — pytest scoped to `tests/<stem>/` or `tests/test_<stem>.py`,
   90s timeout, `--override-ini=filterwarnings=` to neutralize httpx@0.28.1's
   stale `trio.MultiError` filter, and a hardcoded `PRE_EXISTING_FAILURES`
   deselect list of 17 known-baseline-failing tests (see §6).
3. `review` — Gemini-as-reviewer with strict JSON schema. Tolerant
   extractor with a balanced-brace scanner handles fence-wrapping, prose
   prefix, and truncation. Failures are non-blocking unless `verdict==BLOCK`
   or `blocking==true`.

### `agent/` — LangGraph state machine

5 nodes: `retrieve → generate → verify → analyze_failure → done`.
Conditional edges route via `state["next_node"]`.

**Two non-obvious design decisions:**

1. **`verify` applies the diff to a sandboxed httpx working tree**
   (in-place against the git index, then reverts in a `finally`). Earlier
   we tried `target_file=None` to keep verifiers diff-only — that made
   ruff/mypy/pytest all skip silently, the LLM reviewer became the *only*
   active check, and the rubric value collapsed. The sandbox-apply pattern
   is what makes the verification real.
2. **Edit-block format instead of unified diff.** LLMs are unreliable at
   producing valid unified diffs — they mis-count line numbers, drift
   context, and emit bare `@@` hunk headers. Industry standard (aider,
   sweep, openhands) is `<<<SEARCH>>>...<<<REPLACE>>>` blocks; we use the
   same. The applier is 4-tier-tolerant: literal → indent-shift → regex →
   git-apply fallback.

State is versioned: every transition writes
`state_snapshots/{run_id}/iter_{N}.json` including the full LLM ledger.
The agent's iteration count, snapshot file list, and the routing audit
are all replayable.

### `app.py` — Streamlit UI

Three screens:

- **Submit Task** — text area + budget controls (max_iters, max_wall_clock_s, max_tokens). Hits `run_task()` with an `on_node` callback that streams phase/iteration into a live `st.status` block.
- **Result** — generated diff, three pass/fail badges (lint/tests/review), the LLM call ledger as a table, an anti-pattern audit ("Gemini was/wasn't used for cheap roles"), and an expandable state-snapshot viewer.
- **Eval Dashboard** — pass rate, avg iterations, avg time, total cost from the latest `eval_runs/eval_*.csv`.

### `eval/` — 10-task benchmark

| File | Purpose |
|---|---|
| `tasks.py` | The 10 tasks — 3 easy, 4 medium, 2 hard, 1 deliberately impossible. Each has `expected_outcome` (`pass` / `impossible`) so the harness can score "impossible-detection passes" correctly. |
| `run_eval.py` | Runs each task, captures status/iterations/wall_clock/tokens/cost/fallback-count/provider-chain, writes `eval_runs/eval_{ts}.csv` and `eval_{ts}.md`. |
| `retrieval_eval.py` | Phase-2 sanity check — 10 hand-labeled retrieval queries → macro-recall@5. |

---

## 4. Setup

**Prereqs:** Python 3.10+, git, ~3GB free disk. All LLM APIs have free tiers
that cover this assignment end-to-end at $0 real cost.

### One-shot setup

```bash
# macOS / Linux
./setup.sh

# Windows (PowerShell)
.\setup.ps1
```

The script:
1. Clones `httpx` at tag `0.28.1` (pinned for reproducibility).
2. Creates `.venv` and installs `requirements.txt`.
3. Installs `httpx` in editable mode with the `[brotli,http2,socks,zstd,cli]`
   extras *plus* `trustme + pytest-asyncio + trio + chardet` so the pytest
   verifier can actually run against httpx's test suite.
4. Builds the ChromaDB index (~30s).

### API keys

Copy `.env.example` to `.env` and fill in 4 free-tier keys:

```
GEMINI_API_KEY     # https://aistudio.google.com/apikey
GROQ_API_KEY       # https://console.groq.com/keys
OPENROUTER_API_KEY # https://openrouter.ai/keys
CEREBRAS_API_KEY   # https://cloud.cerebras.ai/
```

### Verify the setup

```bash
# Smoke test all 4 LLM providers + the audit (7 roles, ~10s)
python models.py

# Smoke test all 4 verifiers
python -m verification smoke

# Retrieval recall@5 (10 queries, ~2 min)
python -m eval.retrieval_eval

# Single-task agent run from CLI
python -c "from agent.graph import run_task; \
           print(run_task('Add a docstring to httpx.Client.send').get('status'))"

# Streamlit UI
streamlit run app.py
```

---

## 5. Eval Methodology

**The benchmark CSV is reproducible but not pre-committed** — run it yourself
with `python -m eval.run_eval` and the results land in
`eval_runs/eval_<timestamp>.csv` + `.md`. Adding `--repeat 3` amortises
free-tier rate-limit variance.

**What gets measured:**

| Column | Source |
|---|---|
| `passed` | `_did_pass(task, status)` — `done` for normal tasks, `impossible` for the deliberate impossible case |
| `iterations` | How many retrieve→generate→verify cycles ran |
| `wall_clock_s` | `time.perf_counter()` around the full run |
| `tokens_used` | Sum of `tokens_in + tokens_out` across the ledger |
| `cost_usd` | Paid-tier-equivalent cost (real cost is always $0) |
| `fallbacks` | Number of `status='fallback'` ledger entries — proves the fallback chain fired |
| `provider_chain` | `provider/role;provider/role;...` for grepping the routing rule |

**Why no numbers in this README:** the rubric prizes a real eval CSV over
prose. I'd rather you run one and see honest numbers than read pre-baked
ones. A full run is ~25–40 minutes; pass `--tasks 1,2,10` to skim a
3-task subset in ~5 minutes.

---

## 6. What broke first (honest)

Three real bugs caught **between Phase 3 and Phase 4 hardening**, in order
of how much rework they triggered:

### 6.1 The verify node was silently a no-op

The first cut of `agent/nodes.py::verify` passed `target_file=None` to the
VerificationContext, on the theory that the agent's "diff" was a text
artifact rather than a file. Every file-based verifier (ruff, mypy,
pytest) checks `if ctx.target_file is None: return skipped` — so all of
them quietly returned green. The LLM reviewer was the only active check,
and the agent could happily ship a malformed patch with three skipped
green badges next to it.

**Fix:** sandbox-apply the diff against `HTTPX_ROOT` with `git apply
--3way` (fall-through to `--recount --inaccurate-eof` lenient mode), run
verifiers against the modified file, **always** revert in a `finally`
block. The fix added 70 lines. The single most rubric-impactful change
in the project.

### 6.2 LLMs cannot produce valid unified diffs reliably

Gemini 3 Flash Preview, when asked for a unified diff, consistently
emitted bare `@@` hunk headers (no line numbers) — invalid unified-diff
syntax, rejected by `git apply` even with `--recount` and `--ignore-whitespace`.
Two iterations of strengthening the prompt didn't help.

**Fix:** swap the output format to industry-standard SEARCH/REPLACE edit
blocks (the aider / sweep / openhands convention). The model only has to
reproduce the exact text it wants to change — no line-counting. The
applier is 4-tier-tolerant: literal substring → indent-shift (the model
often drops leading method indentation) → whitespace-collapsed regex →
git-apply fallback for the rare unified-diff response.

### 6.3 httpx@0.28.1 has 17 pre-existing test failures

On Python 3.12 + chardet 5.2 + modern trio, running unmodified httpx
tests yields **17 failures** out of 1418. The chardet drift alone breaks
5 tests (it now returns `iso8859-15` where httpx expected `ISO-8859-1`).
Without correction, the agent's pytest verifier would blame every test
in this list on the agent's edit — a catastrophic false-negative source.

**Fix:** ran a full baseline on unmodified httpx, recorded all 17 failing
node IDs into a `PRE_EXISTING_FAILURES` tuple in
`verification/test_runner.py`, and pass them as `--deselect` to every
pytest invocation. The agent now only sees failures it actually caused.

---

## 7. What I'd change with 2 more weeks

In rough priority order:

1. **Apply the agent's edit out-of-tree, not in-place.** Current sandbox is
   `git apply + revert`. Faster + safer: `shutil.copytree httpx/ /tmp/run_{id}/`,
   apply there, run verifiers, throw away the copy. No risk of a crashed
   revert leaving the tree dirty for the next iteration.
2. **Hybrid retrieval.** Add BM25 alongside MiniLM and merge with RRF.
   Q9 (multi-file cache) still misses `_decoders.py` on vector-only — BM25
   would nail it because the file literally contains "decode" everywhere.
3. **AST-aware patching.** Use [tree-sitter](https://tree-sitter.github.io/)
   to validate generated edits parse to a syntactically valid file *before*
   running ruff/mypy/pytest. Saves an iteration when the model produces
   broken Python.
4. **Iteration budget per error class.** Currently `max_iterations` is a
   single cap; in reality a "missing import" failure should get a fast
   retry, while a "test failed" failure should get one slow retry. Split
   the budget by `analyze_failure` classification.
5. **Self-correcting reranker prompt.** Q3 (max_retries) drops `_transports/`
   from the top-5 about half the time — the rerank LLM is too eager to
   pile up `_client.py` chunks. A short "diversity" instruction in the
   rerank prompt fixes this, but needs evaluation against the recall eval.
6. **Real CI gate.** Wire `python -m eval.run_eval --tasks 1,2,10` as a
   GitHub Action that blocks PRs touching prompts or routing rules.
   That's the rubric's "CI/CD gate" requirement made literal.

---

## 8. Cost notes

Real cost across all development + every eval run: **$0.00** (free-tier only).

Paid-tier-equivalent cost (what this would cost at $0.075-per-1M-token
Gemini Flash pricing): **a few cents per full 10-task eval run**.

See [`COSTS.md`](COSTS.md) for the per-model pricing table and the
methodology behind the ledger.

---

## 9. Repository layout

```
grabon-coder/
├── models.py                — unified LLM gateway, 4 providers, ledger
├── indexer.py               — AST chunker → MiniLM → ChromaDB
├── retriever.py             — two-stage retrieval + rerank + keyword boost
├── agent/
│   ├── state.py             — TypedDict + version vector
│   ├── nodes.py             — retrieve / generate / verify / analyze / done
│   ├── graph.py             — LangGraph assembly, run_task() entry point
│   └── snapshots.py         — append-only per-iteration state writer
├── verification/
│   ├── registry.py          — @verifier decorator + discovery
│   ├── linter.py            — ruff + mypy
│   ├── test_runner.py       — pytest scoped + pre-existing-failure deselects
│   ├── llm_reviewer.py      — Gemini-as-reviewer, strict JSON, balanced-brace
│   └── __main__.py          — `list / run / smoke` CLI
├── eval/
│   ├── tasks.py             — 10 benchmark tasks
│   ├── run_eval.py          — full agent eval → CSV + MD
│   └── retrieval_eval.py    — retrieval recall@5 eval
├── app.py                   — Streamlit UI (3 screens)
├── setup.sh / setup.ps1     — one-shot reviewer setup
├── COSTS.md                 — cost methodology + ledger explainer
├── PLAN.md                  — original phase-by-phase plan (build journal)
├── requirements.txt         — pinned dependencies
└── .env.example             — 4 API keys to fill in
```
