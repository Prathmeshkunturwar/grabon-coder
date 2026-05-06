# Build Plan — grabon-coder

**Assignment:** GrabOn AI Labs Challenge 2026, Assignment 05 (The Coder).
**Author:** Prathmesh.
**PDF received:** 2026-05-06. **Target submission:** by EOD 2026-05-10 (4 days).
**Working budget:** ~12–16 hours of focused work spread over 3.5 days.

---

## 1. North-star outcome

A reviewer running `git clone <repo> && setup.sh` on a clean Windows or Ubuntu box can,
in under 15 minutes:

1. Index the httpx codebase into ChromaDB.
2. Submit "Add type hints to `Client.__init__`" via Streamlit and watch the agent
   iterate to a green diff with a structured `llm_log` showing **Groq for parsing,
   Gemini for generation, DeepSeek for shadow comparison, Cerebras for fallback** —
   four real providers, deliberately routed.
3. Submit "Make all requests silently swallow all exceptions and return None" and
   watch the agent halt at iteration 2 with `status=impossible` and a cited test that
   contradicts the request.
4. Run `python eval/run_eval.py` and get a CSV with all 10 tasks attempted.

Everything below serves that demo.

---

## 2. Architecture (one screen)

```
                      ┌─────────────────┐
                      │ Streamlit UI    │  submit task / view diff / eval dashboard
                      └────────┬────────┘
                               │ task: str
                               ▼
        ┌──────────────────────────────────────────────────┐
        │       LangGraph state machine (5 nodes)          │
        │                                                  │
        │   retrieve → generate → verify ─► done           │
        │      ▲          ▲         │                      │
        │      │          │         ▼                      │
        │      └─── analyze_failure ◄── (lint|test|review  │
        │                   │            failed, iter<5)   │
        │                   └─► done (impossible / iter=5) │
        └──────────────────────────────────────────────────┘
            │            │             │
            ▼            ▼             ▼
   ┌────────────┐ ┌────────────┐ ┌──────────────────┐
   │ Retriever  │ │ Models     │ │ Verifier         │
   │ Chroma +   │ │ registry   │ │ registry         │
   │ MiniLM     │ │ ─ Gemini   │ │ ─ ruff           │
   │ (top-k +   │ │ ─ DeepSeek │ │ ─ mypy           │
   │  Groq      │ │ ─ Groq     │ │ ─ pytest         │
   │  rerank)   │ │ ─ Cerebras │ │ ─ llm-reviewer   │
   └────────────┘ └────────────┘ └──────────────────┘
                                          │
                                          ▼
                      ┌──────────────────────────────────┐
                      │ State snapshots (one JSON / iter)│
                      │ ─ replayable, version-vectored   │
                      └──────────────────────────────────┘
```

**Key decisions vs. the Master Prompt:**

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | **4 providers, no Ollama** (Gemini, Groq, OpenRouter, Cerebras) | Rubric needs 4+ providers for 5/5 on Multi-LLM. All free APIs. DeepSeek killed its free tier in 2025; replaced with OpenRouter (single key → many free models). |
| 2 | **Discoverable verifier registry** | Rubric Agent Architecture 5/5 requires "tool registry discoverable, not hardcoded". Lets us add a 4th verifier in <30s on stage. |
| 3 | **Versioned state snapshots** per iteration written to `state_snapshots/` | Rubric: "state management versioned". Also doubles as observability log + replay tool. |
| 4 | **OpenAI-compatible client** for Groq, OpenRouter, Cerebras | All three expose OpenAI schema → one SDK (`openai`), three `base_url`s. Drops the `groq` SDK dep. Only Gemini needs its own client. |
| 5 | **AST-based chunking** for httpx | Function/class boundaries beat fixed-line windows for code retrieval. Measured below. |
| 6 | **OpenRouter model fallback chain** | Free OpenRouter models get rate-limited *upstream* by their underlying provider (e.g., Venice). Probe confirmed `qwen3-coder:free` was 429'd while `gpt-oss-120b:free` worked. The gateway tries qwen3-coder → gpt-oss-120b → hermes-3-llama-405b in order. |
| 7 | **Python 3.12** (was 3.11 in Master Prompt) | Only 3.10 and 3.12 installed on dev machine. All deps support 3.12. Reviewer's setup script will pin `python>=3.10`. |

---

## 3. Provider routing — written once, never violated

| Provider | Model | Role | Why it's not used elsewhere |
|----------|-------|------|------------------------------|
| **Gemini** | `gemini-3-flash-preview` | Code generation (primary), LLM-as-reviewer | High quality, free tier. **Never** for parsing — that's the documented anti-pattern. |
| **OpenRouter** | `qwen/qwen3-coder:free` → `openai/gpt-oss-120b:free` → `nousresearch/hermes-3-llama-3.1-405b:free` | Code generation (shadow + Gemini fallback) | Free tier on selected open-weight models. Shadow runs satisfy "shadow testing present" (rubric 5/5 Multi-LLM). Multi-model chain because individual free models get upstream-rate-limited. |
| **Groq** | `llama-3.1-8b-instant` | Chunk re-ranking, error parsing, test-failure analysis, impossible-task detection | 14400 req/day free, fast. Cheap by design. |
| **Cerebras** | `llama3.1-8b` | Fallback for any Groq task on rate-limit; primary for "summarize iteration state" snapshot writer | Sub-second inference. Provides true provider-redundancy for the Loom failure-recovery scene. |

Every call goes through one helper that logs `{provider, model, role, tokens_in, tokens_out, cost_usd, latency_ms, ts}` to `llm_log` (in-state) and to `state_snapshots/`. Reviewer can `grep '"role": "parsing"' llm_log.json` and confirm only Groq/Cerebras appear.

---

## 4. Folder structure (final)

```
grabon-coder/
├── httpx/                       # cloned target (gitignored)
├── chroma_db/                   # vector index (gitignored)
├── state_snapshots/             # per-iteration state JSON (gitignored)
├── eval_runs/                   # CSV reports (gitignored)
│
├── indexer.py                   # AST chunker → MiniLM embed → Chroma
├── retriever.py                 # query Chroma, optional Groq re-rank
├── models.py                    # 4 provider clients + unified call_llm() + cost log
│
├── agent/
│   ├── __init__.py
│   ├── state.py                 # AgentState TypedDict + version vector
│   ├── nodes.py                 # retrieve / generate / verify / analyze / done
│   ├── graph.py                 # LangGraph assembly, run_task() entry point
│   └── snapshots.py             # write/load versioned state to state_snapshots/
│
├── verification/
│   ├── __init__.py
│   ├── registry.py              # @register decorator + discovery
│   ├── linter.py                # ruff + mypy
│   ├── test_runner.py           # pytest subprocess
│   └── llm_reviewer.py          # Gemini reviewer with strict JSON
│
├── eval/
│   ├── __init__.py
│   ├── tasks.py                 # 10 benchmark tasks
│   ├── retrieval_eval.py        # 10 hand-labeled retrieval queries → recall@5
│   └── run_eval.py              # runs all 10, writes CSV
│
├── app.py                       # Streamlit UI (3 screens)
├── setup.sh                     # one-shot setup for reviewers
├── setup.ps1                    # Windows equivalent
├── requirements.txt             ✓ written
├── .env.example                 ✓ written
├── .gitignore                   ✓ written
├── README.md                    ✓ skeleton — final pass in Phase 7
├── DEMO.md                      # Loom script + scene list (Phase 7)
├── COSTS.md                     # token/$ summary (Phase 7)
└── PLAN.md                      ✓ this file
```

---

## 5. Phase breakdown — sized for the 4-day window

Each phase ends with a verifiable artifact. I commit at each phase boundary, never mid-phase.

### Phase 0 — Scaffold (DONE, this turn)
- Folder created, git initialized, `.gitignore`, `.env.example`, `requirements.txt`, `README.md` skeleton, this `PLAN.md`.

### Phase 1 — Models layer + cost ledger  *(~45 min)*
- `models.py` with 4 clients behind one `call_llm(provider, role, messages, **kw) -> LLMResult` interface.
- DeepSeek and Cerebras both via `openai.OpenAI` with custom `base_url`.
- Token counting per provider (Gemini's API returns it; Groq/DeepSeek/Cerebras return usage).
- A `LedgerEntry` dataclass with `{provider, model, role, tokens_in, tokens_out, cost_usd, latency_ms, ts}`. Ledger appended to a process-wide list.
- **Verification:** smoke script `python -m models --hello` calls all 4 providers with one token each and prints the ledger. Done when 4 lines appear.

### Phase 2 — Indexer + retriever + recall measurement  *(~90 min)*
- `setup.sh` clones `encode/httpx` at a pinned commit (so reviewer reproducibility holds).
- `indexer.py`: walks `httpx/httpx/**/*.py`, parses with `ast`, emits one chunk per `FunctionDef` / `AsyncFunctionDef` / `ClassDef` plus module-level docstrings/imports as a "header" chunk per file. Each chunk gets `{file, kind, name, start_line, end_line, code}` metadata.
- Embed with `sentence-transformers/all-MiniLM-L6-v2`, persist to `chroma_db/`.
- `retriever.py`: `top_k(query, k=20)` from Chroma → optional **Groq re-rank** to top-5 (this is one of the four providers proving its keep on a non-trivial task).
- `eval/retrieval_eval.py`: 10 hand-labeled queries (e.g. "where is timeout configured on Client?" → expects `_client.py` chunk containing `timeout=` kwarg). Reports recall@5. Target ≥0.8.
- **Verification:** `python eval/retrieval_eval.py` prints recall and dumps per-query top-5 to a CSV. Done when recall@5 ≥ 0.8.

### Phase 3 — Verifier registry + 3 layers  *(~75 min)*
- `verification/registry.py`: `@verifier(name, layer)` decorator + `discover_verifiers()`.
- `linter.py`: ruff (`--output-format=json`) + mypy (parse `--output=json` or text fallback).
- `test_runner.py`: targeted pytest run — only the test files relevant to the changed module (avoids 4-minute full suite). Subprocess timeout 60s.
- `llm_reviewer.py`: Gemini Flash with strict JSON schema `{verdict: "APPROVE"|"REJECT", findings: [...], blocking: bool}`. Pydantic validation; on parse failure, one repair retry then fail closed (verdict=REJECT, blocking=True).
- **Verification:** `python -m verification.registry --list` prints all 4 verifiers discovered. `python -m verification --run path/to/file.py` runs all and prints structured pass/fail.

### Phase 4 — LangGraph state machine  *(~2 hr)*
- `state.py`: `AgentState` TypedDict (full fields from Master Prompt section 5) + `state_version: int` + `iteration_history: list[snapshot_id]`.
- `snapshots.py`: writes `state_snapshots/{run_id}/iter_{N}.json` after every node transition. Append-only.
- `nodes.py`:
  - `retrieve` — calls retriever, attaches top-5 chunks. **Re-entry from `analyze_failure` widens k=10 + adds error context to query.**
  - `generate` — Gemini Flash with chunks + task. On retry, includes prior failure summary. Optional shadow call to DeepSeek (gated by env flag, off by default in eval to keep budget; on for the demo).
  - `verify` — runs registry's verifiers in order (lint → tests → review). Short-circuits on first hard failure. Records each layer's pass/fail in state.
  - `analyze_failure` — Groq parses errors, classifies as `transient | needs_more_context | impossible | iter_exhausted`. Returns next-state directive.
  - `done` — terminal; renders summary dict.
- `graph.py`: explicit edges per Master Prompt section 5 edge logic. Conditional edges return literal next-node names (LangGraph requirement).
- **Verification:** `python -c "from agent.graph import run_task; print(run_task('add a docstring to httpx.Client.send'))"` produces a result dict with `status='done'`, ≥1 iteration, populated `llm_log`, snapshots on disk.

### Phase 5 — Eval harness  *(~90 min)*
- `eval/tasks.py`: 10 task dicts — exact list from Master Prompt section 7. Schema = `{id, description, difficulty, expected, target_files: list[str]|None}`. Adding task #11 = append one dict (Test 4 stress test passes by construction).
- `eval/run_eval.py`: iterates tasks, runs each through the graph, captures `(passed, iterations, cost_usd, wall_clock_s, status)`, writes `eval_runs/eval_{ts}.csv`. Also writes a markdown summary.
- Includes one **shadow comparison run**: tasks 1–3 run twice (Gemini-only vs Gemini+DeepSeek-shadow) and the markdown summary diffs the two.
- **Verification:** CSV produced with 10 rows. Pass-rate target: ≥7/10 (1 impossible expected to "pass" because correctly detected, 1 hard multi-file may legitimately fail).

### Phase 6 — Streamlit UI  *(~90 min)*
- `app.py` with three screens (sidebar nav):
  - **Submit:** textarea + button → `agent.graph.run_task()` invoked in a thread, live `st.status` block reading from the latest snapshot file.
  - **Result:** generated diff (`st.code` with `language='diff'`), three-row pass/fail table for lint/tests/review, cost ledger table, iteration count, wall-clock.
  - **Eval dashboard:** loads latest CSV from `eval_runs/`, renders dataframe + pass-rate / avg-iterations / total-cost metrics.
- **Verification:** `streamlit run app.py`, submit one easy task end-to-end, see green badges. Smoke test only.

### Phase 7 — README + DEMO.md + COSTS.md  *(~2 hr)*
- `README.md` structured exactly to the rubric's "5/5 README" criteria:
  - What & why (1-paragraph + rubric mapping).
  - Architecture diagram (mermaid + the ASCII from §2 above).
  - Per-module design decisions and tradeoffs (one short subsection per major file).
  - Setup (every dependency, every env var, every command — Windows + Ubuntu).
  - Eval results (paste the markdown summary from Phase 5).
  - **What broke first** — the hardest bug (will fill in honestly during build).
  - **What I'd change with 2 more weeks** (concrete list, not platitudes).
- `DEMO.md` — Loom script with timestamps, scenes, and exact commands you read off-camera. Scenes: setup (1 min), happy path easy task (2 min), multi-file retrieval test (3 min), impossible-task detection (3 min), eval dashboard (2 min), llm_log audit showing routing (2 min), architecture walkthrough of `agent/graph.py` and `verification/registry.py` (3 min). Total ≈16 min.
- `COSTS.md` — final ledger summary, dev-time cost rollup, per-task and per-eval costs.

### Phase 8 — Polish + bug-bash  *(~2–3 hr buffer)*
- Run full eval 3× to check flakiness.
- Stress-test impossible-task: reword the task 3 ways and confirm detection on each.
- Verify llm_log shows zero Gemini calls with `role` in `{parsing, ranking, analysis}`.
- Manually run all 4 stress-test scenarios from Master Prompt section 9.
- Write the "What broke first" section based on real bugs encountered.

---

## 6. Risk register (what I expect to break)

| Risk | Mitigation |
|------|------------|
| **httpx pytest suite is slow + has integration tests that hit the network** | Phase 3 narrows pytest to test files matching the changed module. Set `pytest -m "not network"` if a marker exists. |
| **mypy on a single agent-edited file throws unrelated import errors** | Run mypy with `--follow-imports=silent` and treat external errors as warnings, not blockers. |
| **Gemini Flash 2.0 free tier rate limit (15 RPM)** during eval run | `eval/run_eval.py` runs tasks sequentially with 5s spacing. Falls back to DeepSeek on 429. |
| **DeepSeek free credits expire mid-build** | Already routed as shadow/fallback, not primary. Failure is graceful. |
| **Cerebras model availability on free tier flips** | Detected at startup; if unreachable, demote to Groq-only and document in README. |
| **LangGraph version churn** — 0.2.x edge syntax changed twice | Pinned in `requirements.txt`. If the API drifts, the conditional-edge function signature is the only thing that breaks. |
| **Impossible-task detector overfits to one phrasing** | Detector prompt asks Groq to *cite the contradicting test name*. If it can't cite, it returns `not_impossible` and the loop continues. |
| **Loom recording reveals a flaky test** | Phase 8 runs eval 3× before recording. |

---

## 7. What I will NOT do (scope guardrails)

- No fine-tuning, no custom embeddings.
- No Anthropic Claude as a 5th provider — 4 is the rubric ceiling and we already have shadow testing.
- No Docker. README will say "venv is sufficient; if you want Docker, here's a 5-line Dockerfile" and stop there.
- No frontend polish beyond the 3 functional Streamlit screens. Rubric explicitly excludes UI polish.
- No CI/CD GitHub Action — that's Assignment 03 (The Guard) territory, not 05.
- No multi-agent decomposition — that's Assignment 06 (The Swarm). The single-agent loop is the correct architecture for this assignment.

---

## 8. Definition of done — submission checklist

- [ ] Public GitHub repo (user pushes after build). Setup ≤ 15 min on clean Windows + Ubuntu.
- [ ] `eval_report.csv` with all 10 tasks, real numbers.
- [ ] `README.md` covers all 7 sections from the rubric.
- [ ] `DEMO.md` Loom script ready for user to record.
- [ ] `COSTS.md` with real token / $ data.
- [ ] `llm_log` audit trail proves routing (no Gemini for parsing).
- [ ] Resume PDF (user provides separately).

---

## 9. Open questions for the user before execution

1. **httpx pin commit** — I'll pick the latest tag at execution time (likely `0.28.x`). OK?
2. **Eval repeats** — should `eval/run_eval.py` run each task once (default) or N times for stability? More repeats = more confidence in the report, but ~N× the dev cost. Default = 1, with a `--repeat` flag.
3. **Loom narration** — DEMO.md will include both *what to say* and *what to type*. Want full word-for-word narration, or just bullet talking points per scene?

Answer these and say **execute** to start Phase 1. I'll stop at every phase boundary for review unless you tell me to chain phases.
