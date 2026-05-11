"""Run the 10 benchmark tasks end-to-end and emit a CSV + Markdown report.

Pass criteria (per task):
  - expected_outcome="pass"        ->  state.status == "done"
  - expected_outcome="impossible"  ->  state.status == "impossible"

The eval is deterministic with respect to the agent's wiring (same retriever,
same routing, same verifier registry); only LLM stochasticity varies. Use
--repeat to amortise that variance for the report.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

from agent.graph import run_task
from eval.tasks import TASKS
from models import get_ledger, reset_ledger


def _did_pass(task: dict, status: str) -> bool:
    """Map (task, final status) -> pass/fail for the eval."""
    expected = task.get("expected_outcome", "pass")
    if expected == "impossible":
        return status == "impossible"
    return status == "done"


def run_eval(repeats: int = 1, task_ids: list[int] | None = None) -> Path:
    out_dir = Path("eval_runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"eval_{ts}.csv"
    md_path = out_dir / f"eval_{ts}.md"

    selected = [t for t in TASKS if (task_ids is None or t["id"] in task_ids)]
    results: list[dict] = []

    for task in selected:
        for run_idx in range(repeats):
            print(f"=== Task {task['id']} ({task['difficulty']})  run {run_idx + 1}/{repeats}  =================")
            print(f"    {task['description'][:90]}")

            reset_ledger()
            t0 = time.perf_counter()
            try:
                state = run_task(task["description"], task["target_files"])
                status = state.get("status", "unknown")
                iterations = state.get("iteration", 0)
                wall_clock_s = state.get("wall_clock_s", time.perf_counter() - t0)
                tokens_used = state.get("tokens_used", 0)
                cost_usd = sum(e.cost_usd for e in get_ledger())
                fallbacks = sum(1 for e in get_ledger() if e.status == "fallback")
                provider_chain = ";".join(
                    f"{e.provider}/{e.role}" for e in get_ledger()
                    if e.status in ("ok", "fallback")
                )
            except Exception as e:
                print(f"    ERROR: {type(e).__name__}: {e}")
                status = f"error:{type(e).__name__}"
                iterations = 0
                wall_clock_s = time.perf_counter() - t0
                tokens_used = sum(le.tokens_in + le.tokens_out for le in get_ledger())
                cost_usd = sum(le.cost_usd for le in get_ledger())
                fallbacks = sum(1 for le in get_ledger() if le.status == "fallback")
                provider_chain = ""

            passed = _did_pass(task, status)

            res = {
                "task_id": task["id"],
                "difficulty": task["difficulty"],
                "expected_outcome": task.get("expected_outcome", "pass"),
                "run": run_idx + 1,
                "passed": passed,
                "status": status,
                "iterations": iterations,
                "wall_clock_s": round(wall_clock_s, 2),
                "tokens_used": tokens_used,
                "fallbacks": fallbacks,
                "cost_usd": round(cost_usd, 6),
                "provider_chain": provider_chain[:300],
            }
            results.append(res)

            mark = "PASS" if passed else "FAIL"
            print(f"    -> [{mark}] status={status}  iters={iterations}  "
                  f"time={wall_clock_s:.1f}s  tokens={tokens_used}  "
                  f"fallbacks={fallbacks}  cost=${cost_usd:.6f}")

    # Write CSV
    if results:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    # Markdown summary
    pass_count = sum(1 for r in results if r["passed"])
    total = len(results)
    total_cost = sum(r["cost_usd"] for r in results)
    total_tokens = sum(r["tokens_used"] for r in results)
    avg_iters = sum(r["iterations"] for r in results) / total if total else 0
    avg_time = sum(r["wall_clock_s"] for r in results) / total if total else 0

    with md_path.open("w", encoding="utf-8") as f:
        f.write(f"# Eval Run Summary -- {ts}\n\n")
        f.write(f"- **Total Runs:** {total} ({len(selected)} tasks x {repeats} repeats)\n")
        f.write(f"- **Pass Rate:** {pass_count}/{total} "
                f"({(pass_count / max(total, 1)) * 100:.1f}%)\n")
        f.write(f"- **Avg Iterations:** {avg_iters:.2f}\n")
        f.write(f"- **Avg Wall Clock:** {avg_time:.1f}s\n")
        f.write(f"- **Total Tokens (paid-equiv):** {total_tokens:,}\n")
        f.write(f"- **Total Cost (paid-equiv):** ${total_cost:.6f}\n")
        f.write(f"- **Total Real Cost (free tier):** $0.000000\n\n")
        f.write("## Per-task Results\n\n")
        f.write("| ID | Difficulty | Expected | Status | Pass | Iters | Time(s) | Tokens | Cost($) |\n")
        f.write("|----|-----------|----------|--------|------|-------|---------|--------|---------|\n")
        for r in results:
            mark = "✓" if r["passed"] else "✗"
            f.write(f"| {r['task_id']} | {r['difficulty']} | {r['expected_outcome']} | "
                    f"{r['status']} | {mark} | {r['iterations']} | "
                    f"{r['wall_clock_s']:.1f} | {r['tokens_used']:,} | "
                    f"{r['cost_usd']:.6f} |\n")

    print(f"\n=== Eval complete ===")
    print(f"  Passed: {pass_count}/{total}  "
          f"(pass-rate {(pass_count / max(total, 1)) * 100:.1f}%)")
    print(f"  Total cost (paid-equiv): ${total_cost:.6f}")
    print(f"  CSV:      {csv_path}")
    print(f"  Markdown: {md_path}")
    return csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the agent eval")
    parser.add_argument("--repeat", type=int, default=1,
                        help="repeats per task (amortise LLM stochasticity)")
    parser.add_argument("--tasks", type=str, default="",
                        help="comma-separated task ids to run (default: all)")
    args = parser.parse_args()
    ids = [int(x) for x in args.tasks.split(",") if x.strip()] if args.tasks else None
    run_eval(args.repeat, ids)
