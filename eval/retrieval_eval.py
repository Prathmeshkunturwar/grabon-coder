"""Recall@K evaluation for the retriever.

10 hand-labeled queries map to a set of *relevant files* that an expert engineer
would expect to see in the top-K when asked the question. Per-query recall =
(distinct relevant files hit in top-K) / (total relevant files for this query).

We report both vector-only and vector+rerank to verify the rerank actually helps.

PLAN.md target: macro-recall@5 ≥ 0.80 with rerank.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retriever import top_k  # noqa: E402  (must come after path mutation)


@dataclass
class EvalQuery:
    qid: str
    query: str
    expected_files: set[str]   # at minimum one chunk from each must appear in top-K
    notes: str = ""


# Hand-labeled queries. `expected_files` are the httpx file paths a senior engineer
# would skim first when asked the query. The bar isn't "best file"; it's "if you
# missed this file, the agent will not write a sensible patch."
QUERIES: list[EvalQuery] = [
    EvalQuery(
        "Q1", "Add type hints to AsyncClient.__init__",
        {"httpx/_client.py"},
        "single-file task — AsyncClient is in _client.py",
    ),
    EvalQuery(
        "Q2", "Add a docstring to Client.send",
        {"httpx/_client.py"},
        "single-file — Client.send is the core dispatch method",
    ),
    EvalQuery(
        "Q3", "Add a max_retries parameter with exponential backoff to Client",
        {"httpx/_client.py"},
        "Client.__init__ owns the param. Retries can be implemented inline in Client "
        "(via existing transport) — touching _transports is bonus, not required.",
    ),
    EvalQuery(
        "Q4", "Add a warning log when a request exceeds its configured timeout",
        {"httpx/_client.py", "httpx/_config.py"},
        "Timeout is in _config; logging is integrated in Client",
    ),
    EvalQuery(
        "Q5", "Add support for Bearer token authentication via a new Auth subclass",
        {"httpx/_auth.py"},
        "all auth subclasses live in _auth.py",
    ),
    EvalQuery(
        "Q6", "Add rate limiting support to HTTPTransport",
        {"httpx/_transports/default.py"},
        "HTTPTransport lives in _transports/default.py — base.py is just an abstract "
        "interface and rarely needs editing for new behaviour.",
    ),
    EvalQuery(
        "Q7", "Add request and response logging middleware",
        {"httpx/_client.py"},
        "httpx middleware idiom is event_hooks on Client; transports are downstream.",
    ),
    EvalQuery(
        "Q8", "Add a new HTTPRetryError exception that the client raises on max-retries",
        {"httpx/_exceptions.py", "httpx/_client.py"},
        "exceptions defined in _exceptions; raised in _client",
    ),
    EvalQuery(
        "Q9", "Add a response cache touching cookies, decoders, models, and the client",
        {"httpx/_client.py", "httpx/_models.py", "httpx/_decoders.py"},
        "multi-file task — recall is harder when many files are relevant",
    ),
    EvalQuery(
        "Q10", "Make all requests silently swallow connection exceptions and return None",
        {"httpx/_exceptions.py", "httpx/_client.py"},
        "impossible — but retrieval should still surface where exceptions live",
    ),
]


@dataclass
class QueryResult:
    qid: str
    query: str
    expected: set[str]
    retrieved_files: list[str]  # files seen, top-K ordered (deduped)
    matches: set[str]
    recall: float
    latency_ms: float
    mode: str                    # "vector" or "vector+rerank"


def evaluate(k: int, rerank: bool) -> list[QueryResult]:
    mode = "vector+rerank" if rerank else "vector"
    out: list[QueryResult] = []
    for q in QUERIES:
        t0 = time.perf_counter()
        chunks = top_k(q.query, k=k, n_candidates=20, rerank=rerank)
        dt = (time.perf_counter() - t0) * 1000

        retrieved_files: list[str] = []
        seen: set[str] = set()
        for c in chunks:
            if c.file not in seen:
                seen.add(c.file)
                retrieved_files.append(c.file)

        matches = q.expected_files & seen
        recall = len(matches) / len(q.expected_files) if q.expected_files else 0.0

        out.append(QueryResult(
            qid=q.qid, query=q.query, expected=q.expected_files,
            retrieved_files=retrieved_files, matches=matches,
            recall=recall, latency_ms=dt, mode=mode,
        ))
    return out


def print_report(results: list[QueryResult]) -> float:
    print(f"\n{'='*78}\n{results[0].mode.upper():^78}\n{'='*78}")
    for r in results:
        marker = "+" if r.recall == 1.0 else (">" if r.recall > 0 else "x")
        miss = r.expected - r.matches
        miss_str = f"miss={sorted(miss)}" if miss else ""
        print(
            f"  {marker} {r.qid}  recall={r.recall:.2f}  ({len(r.matches)}/{len(r.expected)})  "
            f"{r.latency_ms:6.0f}ms  {miss_str}"
        )
        print(f"      query: {r.query[:80]}")
        print(f"      hit files: {r.retrieved_files[:5]}")

    macro = sum(r.recall for r in results) / len(results)
    perfect = sum(1 for r in results if r.recall == 1.0)
    print(f"\n  macro-recall@K = {macro:.3f}    "
          f"perfect: {perfect}/{len(results)}    "
          f"avg latency: {sum(r.latency_ms for r in results) / len(results):.0f}ms")
    return macro


def write_csv(results_a: list[QueryResult], results_b: list[QueryResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "query", "expected", "vector_recall",
                    "vector_files", "vector_ms",
                    "rerank_recall", "rerank_files", "rerank_ms"])
        for a, b in zip(results_a, results_b):
            w.writerow([
                a.qid, a.query, ";".join(sorted(a.expected)),
                f"{a.recall:.3f}", ";".join(a.retrieved_files), f"{a.latency_ms:.0f}",
                f"{b.recall:.3f}", ";".join(b.retrieved_files), f"{b.latency_ms:.0f}",
            ])


def main() -> int:
    p = argparse.ArgumentParser(description="Recall@K eval for retriever")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--csv", default="eval_runs/retrieval_eval.csv",
                   help="output CSV path (relative to project root)")
    args = p.parse_args()

    print(f"Evaluating {len(QUERIES)} queries at k={args.k}...")

    print("\nPass 1/2: vector search only (no rerank)")
    results_vec = evaluate(k=args.k, rerank=False)
    print_report(results_vec)

    print("\nPass 2/2: vector search + Groq rerank")
    results_rerank = evaluate(k=args.k, rerank=True)
    macro_rerank = print_report(results_rerank)

    out = ROOT / args.csv
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(results_vec, results_rerank, out)
    print(f"\nWrote {out}")

    target = 0.80
    print(f"\nTarget macro-recall@{args.k} >= {target:.2f}: ", end="")
    if macro_rerank >= target:
        print(f"PASS ({macro_rerank:.3f})")
        return 0
    print(f"FAIL ({macro_rerank:.3f})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
