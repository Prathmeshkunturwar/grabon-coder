# grabon-coder

GrabOn AI Labs — Assignment 05 (The Coder).

Coding agent that takes a natural-language task, retrieves context from the **httpx**
codebase via ChromaDB + MiniLM, generates a code diff, runs ruff + mypy + pytest +
LLM-reviewer, and iterates up to 5 times until checks pass or it reports why it cannot.

> **Status:** scaffolding only. Implementation pending — see [`PLAN.md`](./PLAN.md).
