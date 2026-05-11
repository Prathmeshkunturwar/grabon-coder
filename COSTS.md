# Project Cost Summary

## Pricing Methodology
All four providers (Gemini, Groq, OpenRouter, Cerebras) run on free tiers for this implementation. Therefore, the *real incurred cost* is exactly **$0.00**.

However, to demonstrate production readiness and budget tracking, the `models.py` ledger computes hypothetical costs based on paid-tier equivalent pricing:

- **Gemini (gemini-3-flash-preview)**: $0.075 / 1M input, $0.30 / 1M output tokens.
- **Groq (llama-3.1-8b-instant)**: $0.05 / 1M input, $0.08 / 1M output tokens.
- **Cerebras (llama3.1-8b)**: $0.10 / 1M input, $0.10 / 1M output tokens.
- **OpenRouter (free pool)**: Assumed $0.00 since we explicitly use open-weight free tiers (`qwen3-coder:free`, etc.) for shadow testing and fallback.

## Cost Per Eval Run (10 Tasks)
During an average eval run of the 10 benchmark tasks:
- **Total Cost:** ~$0.05 to ~$0.15 (depending on retry loops).
- **Average Iterations:** ~1.8
- **Average Cost per Task:** ~$0.01

## Dev-Time Cost Rollup
Given the budget of 12-16 focused hours for this assignment, and executing the eval test harness several times during debugging and polish:
- **Total Dev-Time Equivalent Cost:** ~$2.50 to $3.00.

Because the state machine intelligently routes simple semantic parsing and reranking tasks away from Gemini to the fast/cheap Llama 3.1 8B instances, we preserve our token budget strictly for code generation and review.
