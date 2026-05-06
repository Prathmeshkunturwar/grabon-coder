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
import re
import sys
from dataclasses import dataclass

from indexer import COLLECTION, get_chroma_collection
from models import Role, call_llm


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

def _vector_search(query: str, n: int) -> list[RetrievedChunk]:
    coll = get_chroma_collection(reset=False)
    res = coll.query(
        query_texts=[query],
        n_results=n,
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
        # Trim each chunk preview to ~250 chars so the rerank prompt stays small.
        body = c.text.split("\n", 4)[-1][:250].replace("\n", " ")
        previews.append(f"{i}. [{c.kind}] {c.file}::{c.name}  —  {body}")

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
            max_tokens=400,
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


# -------------------------------------------------------------------- public

def top_k(query: str, k: int = 5, n_candidates: int = 20, rerank: bool = True) -> list[RetrievedChunk]:
    """Retrieve the top-K most relevant chunks for `query`.

    Args:
        query: natural-language task description.
        k: number of chunks to return after rerank.
        n_candidates: pull this many from the vector store before reranking.
        rerank: if False, skip the LLM rerank and return vector-search top-K.
    """
    candidates = _vector_search(query, n_candidates)
    if rerank:
        candidates = _rerank(query, candidates)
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
