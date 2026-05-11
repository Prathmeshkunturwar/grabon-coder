"""Retrieval interface over the ChromaDB index built by indexer.py.

Two-stage retrieval:
  1. Vector search (MiniLM, cosine) returns the top-N candidates from Chroma.
  2. Optional cheap-LLM rerank (Groq Llama 3.1 8B) re-orders those N to top-K
     using the actual query semantics + chunk metadata. Cheap because it's a
     single ~200-token prompt that reasons over short chunk previews, not the
     full code body.

The agent's `retrieve` node calls `top_k(query, k=5)` and gets back a list of
RetrievedChunk dataclasses ready to be stitched into the codegen prompt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from indexer import COLLECTION, get_chroma_collection
from models import Role, call_llm

# Identifier-shaped tokens worth boosting (alphanumeric + underscore, len >= 4).
# Common English words that look like identifiers but aren't useful for boosting.
_STOPWORD_TOKENS: frozenset[str] = frozenset({
    "add", "the", "and", "for", "with", "that", "from", "this", "into", "make",
    "all", "new", "use", "uses", "via", "when", "should", "must", "have", "has",
    "test", "tests", "import", "imports",
    # Project-specific words that match many chunks (would over-boost):
    "client", "request", "response",
})

# Distance threshold below which the vector top-1 is "very confident" — skip rerank.
# MiniLM cosine: <0.3 is a hard match, 0.3–0.5 is good, >0.5 is loose.
RERANK_SKIP_THRESHOLD = 0.40


@dataclass
class RetrievedChunk:
    chunk_id: str
    file: str
    kind: str
    name: str
    parent: str | None
    start_line: int
    end_line: int
    score: float            # cosine distance from MiniLM (lower = closer)
    rerank_score: float | None  # 0..1 from rerank LLM, or None if no rerank
    text: str

    def short_label(self) -> str:
        loc = f"L{self.start_line}-{self.end_line}"
        ident = f"{self.parent}.{self.name}" if self.parent else self.name
        return f"{self.file}::{ident} [{self.kind}, {loc}]"


# ---------------------------------------------------------- vector retrieval

def _vector_search(query: str, n: int, include_tests: bool = False) -> list[RetrievedChunk]:
    coll = get_chroma_collection(reset=False)
    where = None if include_tests else {"is_test": False}
    res = coll.query(
        query_texts=[query],
        n_results=n,
        where=where,
        include=["metadatas", "distances", "documents"],
    )
    out: list[RetrievedChunk] = []
    for meta, dist, doc, cid in zip(
        res["metadatas"][0],
        res["distances"][0],
        res["documents"][0],
        res["ids"][0],
    ):
        out.append(RetrievedChunk(
            chunk_id=cid,
            file=meta["file"],
            kind=meta["kind"],
            name=meta["name"],
            parent=(meta.get("parent") or None),
            start_line=int(meta["start_line"]),
            end_line=int(meta["end_line"]),
            score=float(dist),
            rerank_score=None,
            text=doc,
        ))
    return out


# ---------------------------------------------------------------- rerank

_RERANK_SYSTEM = (
    "You are a code-search reranker. Given a natural-language task and a numbered "
    "list of code-chunk previews from a real codebase, return ONLY a JSON object "
    "of the form {\"ranking\": [<index>, <index>, ...]} where the indexes are the "
    "original 1-based numbers, ordered most-relevant-first. Include EVERY index "
    "exactly once. No prose, no markdown."
)


def _rerank(query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Use a cheap model (Groq) to rerank vector-search candidates.

    Falls back to the original ordering if the model returns garbage.
    """
    if not candidates:
        return candidates

    previews: list[str] = []
    for i, c in enumerate(candidates, start=1):
        # Trim each chunk preview to ~180 chars so 20 chunks fit comfortably
        # in the rerank prompt (20 * 180 = 3600 chars body + headers).
        body = c.text.split("\n", 4)[-1][:180].replace("\n", " ")
        previews.append(f"{i}. [{c.kind}] {c.file}::{c.name}  --  {body}")

    user = (
        f"TASK: {query}\n\n"
        f"CHUNKS ({len(candidates)} total):\n" + "\n".join(previews) + "\n\n"
        f"Return the ranking JSON now."
    )

    try:
        result = call_llm(
            Role.RANK,
            [
                {"role": "system", "content": _RERANK_SYSTEM},
                {"role": "user", "content": user},
            ],
            # 800 leaves headroom: a 20-item ranking is ~80 tokens, plus the
            # `{"ranking": [...]}` envelope. 400 truncated under reasoning models.
            max_tokens=800,
            temperature=0.0,
            json_mode=True,
        )
        data = _extract_json(result.text)
        order = data.get("ranking") if isinstance(data, dict) else None
        if not isinstance(order, list):
            return candidates

        # Defensively dedupe + clip out-of-range; pad with leftover indices.
        seen: set[int] = set()
        clean: list[int] = []
        for raw in order:
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if 1 <= idx <= len(candidates) and idx not in seen:
                seen.add(idx)
                clean.append(idx)
        for i in range(1, len(candidates) + 1):
            if i not in seen:
                clean.append(i)

        # Attach a rerank_score = 1.0 for #1, decaying linearly to 0 at last.
        n = len(clean)
        reranked: list[RetrievedChunk] = []
        for rank, idx in enumerate(clean):
            c = candidates[idx - 1]
            score = 1.0 - (rank / max(n - 1, 1))
            reranked.append(RetrievedChunk(
                chunk_id=c.chunk_id, file=c.file, kind=c.kind, name=c.name,
                parent=c.parent, start_line=c.start_line, end_line=c.end_line,
                score=c.score, rerank_score=score, text=c.text,
            ))
        return reranked
    except Exception as e:
        print(f"  [rerank skipped] {type(e).__name__}: {str(e)[:80]}", file=sys.stderr)
        return candidates


def _extract_json(text: str) -> object:
    """Some providers wrap JSON in ```json fences even with json_mode. Strip them."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fall back to bracket-matched substring.
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last > first:
            try:
                return json.loads(text[first : last + 1])
            except json.JSONDecodeError:
                pass
    return None


# --------------------------------------------------- keyword/symbol boost

def _keyword_supplement(
    query: str,
    seen_ids: set[str],
    include_tests: bool = False,
    max_supplement: int = 3,
) -> list[RetrievedChunk]:
    """Find chunks whose file-name or symbol-name appears as a literal token in
    the query but were not retrieved by vector search.

    Fixes a real failure mode: queries like "add a cache touching cookies,
    decoders, models" name files explicitly that semantic similarity misses.
    """
    tokens = {
        t.lower()
        for t in re.findall(r"[a-zA-Z_][a-zA-Z_0-9]{3,}", query)
    } - _STOPWORD_TOKENS
    if not tokens:
        return []

    coll = get_chroma_collection(reset=False)
    where = None if include_tests else {"is_test": False}
    data = coll.get(where=where, include=["metadatas", "documents"])

    matches: list[tuple[int, RetrievedChunk]] = []
    for cid, meta, doc in zip(data["ids"], data["metadatas"], data["documents"]):
        if cid in seen_ids:
            continue
        # Compute token-match score against the file's basename and the symbol name.
        file_base = meta["file"].lower().split("/")[-1].split(".")[0]
        name_lc = (meta["name"] or "").lower()
        score = 0
        for t in tokens:
            if t == name_lc or t == file_base:
                score += 2          # exact match weighs more
            elif t in name_lc or t in file_base:
                score += 1
        if score > 0:
            matches.append((
                score,
                RetrievedChunk(
                    chunk_id=cid,
                    file=meta["file"],
                    kind=meta["kind"],
                    name=meta["name"],
                    parent=(meta.get("parent") or None),
                    start_line=int(meta["start_line"]),
                    end_line=int(meta["end_line"]),
                    score=999.0,           # vector distance unknown — flag with high value
                    rerank_score=None,
                    text=doc,
                ),
            ))

    matches.sort(key=lambda x: -x[0])
    return [c for _, c in matches[:max_supplement]]


# -------------------------------------------------------------------- public

def top_k(
    query: str,
    k: int = 5,
    n_candidates: int = 20,
    rerank: bool = True,
    keyword_boost: bool = True,
    include_tests: bool = False,
) -> list[RetrievedChunk]:
    """Retrieve the top-K most relevant chunks for `query`.

    Pipeline:
      1. Vector search returns `n_candidates` chunks. By default tests are excluded
         (codegen wants source). The agent's impossible-task detector will call
         this with include_tests=True to look up contradicting test cases.
      2. If `keyword_boost`, supplement with chunks whose file/name matches a
         literal token in the query (catches lexical mentions vector search misses).
      3. If `rerank` AND vector top-1 distance > RERANK_SKIP_THRESHOLD, run the
         Groq rerank. Otherwise skip — vector is already confident, rerank just
         adds latency without changing the order much.

    Returns top-K. Logs the decision (rerank applied? boost added items?) to stderr
    so the agent's snapshot can attribute retrieval cost.
    """
    candidates = _vector_search(query, n_candidates, include_tests=include_tests)

    if keyword_boost:
        seen = {c.chunk_id for c in candidates}
        boosted = _keyword_supplement(query, seen, include_tests=include_tests)
        if boosted:
            print(
                f"  [retriever] keyword-boosted {len(boosted)} chunk(s): "
                f"{[c.short_label() for c in boosted]}",
                file=sys.stderr,
            )
            candidates = boosted + candidates

    confident = bool(candidates) and candidates[0].score < RERANK_SKIP_THRESHOLD
    if rerank and not confident:
        candidates = _rerank(query, candidates)
    elif rerank and confident:
        print(
            f"  [retriever] vector top-1 distance {candidates[0].score:.3f} "
            f"< {RERANK_SKIP_THRESHOLD} — skipping rerank",
            file=sys.stderr,
        )

    return candidates[:k]


# ----------------------------------------------------------------------- cli

def _cli() -> int:
    p = argparse.ArgumentParser(description="Query the httpx code retriever")
    p.add_argument("query", type=str, help="natural-language task")
    p.add_argument("-k", type=int, default=5, help="how many chunks to return")
    p.add_argument("-n", type=int, default=20, help="vector-search candidate pool size")
    p.add_argument("--no-rerank", action="store_true", help="skip the Groq rerank")
    args = p.parse_args()

    chunks = top_k(args.query, k=args.k, n_candidates=args.n, rerank=not args.no_rerank)
    print(f"Top {len(chunks)} for: {args.query!r}\n")
    for i, c in enumerate(chunks, 1):
        rr = f" rerank={c.rerank_score:.2f}" if c.rerank_score is not None else ""
        print(f"  {i}. [{c.score:.3f}{rr}] {c.short_label()}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
