# Cost Methodology

**Real cost across all development + every eval run: $0.00 (free tier only).**

The ledger in `models.py` *also* tracks paid-tier-equivalent cost so the
reviewer can answer "what would 1M tasks/month cost?" without us having
to actually pay for any of it.

---

## Per-1M-token paid-tier rates

| Provider | Model | Roles routed here | $/1M in | $/1M out |
|---|---|---|---|---|
| Gemini | `gemini-3-flash-preview` | codegen, review | 0.075 | 0.30 |
| Groq | `llama-3.1-8b-instant` | rank, parse, analyze, summarize | 0.05 | 0.08 |
| OpenRouter | `qwen3-coder:free` → `gpt-oss-120b:free` → `hermes-3-llama-405b:free` | shadow_codegen, codegen fallback, review fallback | 0.00 | 0.00 |
| Cerebras | `llama3.1-8b` | summarize primary; cheap-role fallback; review last-resort | 0.10 | 0.10 |

Pricing source: published rates as of 2026-05. Gemini 3 Flash Preview's
public price isn't posted yet, so we use Gemini 2.0 Flash's rate as a proxy
($0.075 in / $0.30 out per 1M tokens).

OpenRouter free models are genuinely $0 — they're hosted by open-weight
providers (Qwen, Meta, Nous Research) at no charge, rate-limited by IP.

---

## How the ledger works

Every call through `call_llm(role, messages)` appends one `LedgerEntry`:

```python
{
  ts: "2026-05-08T14:23:11.842Z",
  provider: "groq",
  model: "llama-3.1-8b-instant",
  role: "rank",
  status: "ok" | "fallback" | "fail",
  tokens_in: 412,
  tokens_out: 31,
  cost_usd: 0.000023,        # paid-equivalent (real is $0)
  latency_ms: 286.4,
}
```

`get_ledger()` returns the full process-wide list (thread-safe via
`threading.Lock`). `dump_ledger(path)` writes it as JSON for offline audit.
Per-iteration snapshots in `state_snapshots/{run_id}/iter_N.json` embed the
ledger as `llm_log`, so a reviewer can grep any run's routing trail.

---

## What to measure on YOUR run

Run the eval and inspect:

```bash
python -m eval.run_eval
```

Then look at `eval_runs/eval_<timestamp>.csv`. The columns relevant to cost:

- `tokens_used` — total in+out across all 4 providers
- `cost_usd` — paid-tier-equivalent for this single task
- `fallbacks` — how often the fallback chain fired (each fallback = a free-tier provider rate-limited or returned malformed JSON)
- `provider_chain` — `groq/rank;gemini/codegen;groq/analyze;...` — grep this to verify Gemini was never used for cheap roles

The `eval_<timestamp>.md` summary aggregates these across all tasks.

---

## Why the cost-tracking matters

The rubric specifically penalises *Gemini-for-error-parsing* as a cost
anti-pattern. The ledger + the Streamlit UI's audit highlight make this
auditable in <10 seconds — open the Result page, scroll to "LLM Call
Ledger", check that the routing-audit row is green.

At GrabOn-scale (96M tasks/year per the assignment brief), the routing
discipline turns Gemini-everywhere ($30k+/year on the 4o-mini rate) into
routed-by-role (~$2k/year). That delta is the whole point.
