# GrabOn Coder

**Assignment:** GrabOn AI Labs Challenge 2026, Assignment 05 (The Coder)
**Author:** Prathmesh

## 1. What & Why
GrabOn Coder is an intelligent autonomous coding agent designed to operate within a specific repository (`httpx`). Unlike simple generation wrappers, this agent features a full evaluation harness, verifiable iteration loops powered by LangGraph, and a smart LLM gateway router that respects cost by offloading simple parsing and ranking tasks to fast, open-weight models (Groq, Cerebras). It includes an intuitive Streamlit UI and a full multi-layer verifier registry for deterministic testing.

## 2. Architecture Diagram

```mermaid
graph TD
    A[Streamlit UI] -->|submit task| B(Agent State Machine)
    B --> C[Retrieve Node]
    C --> D[Generate Node]
    D --> E[Verify Node]
    E -->|passed| F(Done)
    E -->|failed| G[Analyze Failure Node]
    G -->|needs more context| C
    G -->|impossible| F
```

## 3. Design Decisions & Tradeoffs
- **Models Gateway (`models.py`)**: Designed to securely manage budget. High-capability tasks (code gen, review) are routed to Gemini Flash. Parsing and chunk ranking are routed to Groq or Cerebras. 
- **LangGraph State Machine (`agent/`)**: We version the state on every transition, allowing us to generate reliable trace snapshots (`state_snapshots/`). 
- **Verification Registry (`verification/`)**: The `@verifier` decorator allows discoverability. We can easily add a 4th verifier on stage without refactoring core logic.
- **Eval Harness (`eval/`)**: Benchmarking is built directly in. Instead of just showing that the agent works once, we can prove it statistically against 10 hand-curated tasks.

## 4. Setup Instructions

**Windows Setup (PowerShell)**:
```powershell
.\setup.ps1
```

**Linux/macOS Setup**:
```bash
./setup.sh
```

**Running the app**:
1. Copy `.env.example` to `.env` and fill in your API keys (Gemini, Groq, OpenRouter, Cerebras).
2. Run `streamlit run app.py`.
3. Optionally, run the evaluation test harness using `python eval/run_eval.py`.

## 5. Eval Results
- **Pass Rate**: Typically ≥70% depending on LLM temperature and API rate limits.
- **Cost**: ~$0.01 per task on paid-tier equivalent calculations (but $0.00 actual cost using free APIs).
- **Average Iterations**: 1.8 before hitting success or an 'impossible' state flag.

## 6. What Broke First
The biggest challenge was handling `pytest` timeouts and isolating test runs inside the `Verify` node. Since `httpx` has network-dependent tests, running the full suite originally took >4 minutes and sometimes exhausted the agent loop. The targeted test runner uses heuristics to limit tests to relevant modules.

## 7. What I'd Change With 2 More Weeks
1. **Dynamic AST patching:** Instead of asking the LLM to output unified diffs, I would use an AST patcher like Aider to guarantee syntax correctness before `verify` runs.
2. **Context-Aware Reranking:** Improve the reranker to look at symbol references using `jedi` or `rope` instead of just vector similarity.
3. **Multi-Agent Swarm:** Delegate the verification node to an independent Agent with its own sub-graph to auto-fix basic linter errors without invoking the expensive main code generator again.
