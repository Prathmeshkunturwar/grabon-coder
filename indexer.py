"""AST-based chunker for the httpx codebase, persisted into ChromaDB.

Strategy (vs. naive line-window chunking):
  - One chunk per top-level function, async function, or class.
  - One "header" chunk per file containing imports + module docstring + the names
    of everything else in the file (so retrieval finds files even when the query
    matches metadata, not body code).
  - Methods are emitted as standalone chunks but tagged with their parent class.

Each chunk's stored text is a small block: the AST source segment plus a
`PATH:` / `KIND:` / `NAME:` header line. The header dramatically improves recall
for natural-language queries because the embedding model sees the symbol name in
plain text, not just inside a function signature.

CLI:
    python indexer.py index           # build chroma_db/ from httpx/
    python indexer.py stats           # how many chunks, by kind
    python indexer.py peek <query>    # raw similarity search (no rerank)
"""
from __future__ import annotations

import argparse
import ast
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Silence ChromaDB telemetry on three orthogonal fronts because chromadb 0.5.23
# has an arity-mismatch bug in its posthog wrapper that the env-var + Settings
# checks don't fully suppress:
#   1. Env var      -> some telemetry codepaths bail out early.
#   2. Settings()    -> passed in get_chroma_collection() below.
#   3. Logger level -> shuts up the "Failed to send telemetry event" warnings
#                      that still leak from chromadb.telemetry.product.posthog.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
logging.getLogger("chromadb.telemetry").setLevel(logging.ERROR)
logging.getLogger("chromadb.telemetry.product").setLevel(logging.ERROR)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

ROOT = Path(__file__).resolve().parent
HTTPX_PKG = ROOT / "httpx" / "httpx"        # only the library code, not tests
HTTPX_TESTS = ROOT / "httpx" / "tests"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "httpx-code"
EMBED_MODEL = "all-MiniLM-L6-v2"


@dataclass
class Chunk:
    chunk_id: str
    file: str               # relative posix path
    kind: str               # "function" | "async_function" | "class" | "method" | "header"
    name: str               # symbol name, or "<header>"
    parent: str | None      # class name for methods, else None
    start_line: int
    end_line: int
    text: str
    is_test: bool = False   # True for chunks under tests/ — used by impossible-task detection


# ----------------------------------------------------------------- chunker

def _read_source(path: Path) -> tuple[str, ast.Module] | None:
    try:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        return src, tree
    except (SyntaxError, UnicodeDecodeError) as e:
        print(f"  skip {path}: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _segment(src: str, node: ast.AST) -> str:
    seg = ast.get_source_segment(src, node)
    return seg if seg is not None else ""


def _header_chunk(rel: str, src: str, tree: ast.Module) -> Chunk | None:
    """One chunk per file: docstring + imports + names of every top-level def/class.
    Lets a query like 'where are auth helpers defined' find the file via metadata.
    """
    docstring = ast.get_docstring(tree) or ""
    imports: list[str] = []
    symbol_names: list[str] = []

    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            seg = _segment(src, n)
            if seg:
                imports.append(seg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbol_names.append(n.name)

    if not (docstring or imports or symbol_names):
        return None

    body = []
    if docstring:
        body.append(f'"""{docstring}"""')
    if imports:
        body.append("\n".join(imports))
    if symbol_names:
        body.append("# Top-level symbols: " + ", ".join(symbol_names))

    text = f"# FILE: {rel}\n# KIND: header\n\n" + "\n\n".join(body)
    return Chunk(
        chunk_id=f"{rel}::__header__",
        file=rel,
        kind="header",
        name="<header>",
        parent=None,
        start_line=1,
        end_line=tree.body[-1].end_lineno if tree.body and hasattr(tree.body[-1], "end_lineno") else 1,
        text=text,
    )


def _node_chunk(rel: str, src: str, node: ast.AST, parent: str | None = None) -> Chunk | None:
    if isinstance(node, ast.AsyncFunctionDef):
        kind = "async_function" if parent is None else "method"
    elif isinstance(node, ast.FunctionDef):
        kind = "function" if parent is None else "method"
    elif isinstance(node, ast.ClassDef):
        kind = "class"
    else:
        return None

    seg = _segment(src, node)
    if not seg:
        return None

    name = node.name  # type: ignore[attr-defined]
    suffix = f"{parent}.{name}" if parent else name
    header = f"# FILE: {rel}\n# KIND: {kind}\n# NAME: {suffix}\n\n"

    # Include start_line in the id so property getters/setters (same name,
    # different decorators) and conditional re-definitions don't collide.
    return Chunk(
        chunk_id=f"{rel}::{suffix}@L{node.lineno}",
        file=rel,
        kind=kind,
        name=name,
        parent=parent,
        start_line=node.lineno,
        end_line=getattr(node, "end_lineno", node.lineno),
        text=header + seg,
    )


def chunk_file(rel: str, path: Path) -> list[Chunk]:
    parsed = _read_source(path)
    if parsed is None:
        return []
    src, tree = parsed

    chunks: list[Chunk] = []
    hdr = _header_chunk(rel, src, tree)
    if hdr is not None:
        chunks.append(hdr)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            c = _node_chunk(rel, src, node)
            if c:
                chunks.append(c)
        elif isinstance(node, ast.ClassDef):
            c = _node_chunk(rel, src, node)
            if c:
                chunks.append(c)
            # Emit each method of the class as its own chunk too, tagged with parent.
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m = _node_chunk(rel, src, sub, parent=node.name)
                    if m:
                        chunks.append(m)

    return chunks


# ------------------------------------------------------------------ pipeline

def collect_chunks(include_tests: bool = False) -> list[Chunk]:
    if not HTTPX_PKG.exists():
        raise SystemExit(
            f"httpx/ not found at {HTTPX_PKG.parent}. Did you clone it? "
            "See setup steps in README.md."
        )
    roots: list[tuple[Path, str]] = [(HTTPX_PKG, "httpx")]
    if include_tests:
        roots.append((HTTPX_TESTS, "tests"))

    all_chunks: list[Chunk] = []
    for root, prefix in roots:
        is_test = (prefix == "tests")
        for path in sorted(root.rglob("*.py")):
            rel = f"{prefix}/{path.relative_to(root).as_posix()}"
            for c in chunk_file(rel, path):
                if is_test:
                    c.is_test = True
                all_chunks.append(c)
    return all_chunks


def get_chroma_collection(reset: bool = False):
    # Settings(anonymized_telemetry=False) is the reliable kill-switch — the
    # ANONYMIZED_TELEMETRY env var alone is buggy in 0.5.x and still emits
    # "capture() takes 1 positional argument but 3 were given" lines on every
    # client / collection / add event. Settings shuts it all down at the source.
    from chromadb.config import Settings
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )


def index(reset: bool = True, include_tests: bool = False) -> int:
    print(f"Collecting chunks (include_tests={include_tests})...")
    t0 = time.perf_counter()
    chunks = collect_chunks(include_tests=include_tests)
    print(f"  {len(chunks)} chunks from {len({c.file for c in chunks})} files "
          f"in {time.perf_counter() - t0:.2f}s")

    print(f"Embedding with {EMBED_MODEL} and writing to {CHROMA_DIR}/...")
    t0 = time.perf_counter()
    coll = get_chroma_collection(reset=reset)

    # Batch to keep embedding memory bounded.
    BATCH = 64
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        coll.add(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[
                {
                    "file": c.file,
                    "kind": c.kind,
                    "name": c.name,
                    "parent": c.parent or "",
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "is_test": c.is_test,
                }
                for c in batch
            ],
        )
        sys.stdout.write(f"\r  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}")
        sys.stdout.flush()
    print(f"\n  done in {time.perf_counter() - t0:.2f}s")
    return len(chunks)


def stats() -> None:
    coll = get_chroma_collection(reset=False)
    n = coll.count()
    print(f"{n} chunks in collection '{COLLECTION}'")
    if n == 0:
        print("  (run `python indexer.py index` first)")
        return
    sample = coll.get(limit=min(n, 1000), include=["metadatas"])
    by_kind: dict[str, int] = {}
    by_file: dict[str, int] = {}
    for m in sample["metadatas"]:
        by_kind[m["kind"]] = by_kind.get(m["kind"], 0) + 1
        by_file[m["file"]] = by_file.get(m["file"], 0) + 1
    print(f"  by kind: {sorted(by_kind.items(), key=lambda x: -x[1])}")
    print(f"  files:   {len(by_file)}")
    print(f"  largest: {sorted(by_file.items(), key=lambda x: -x[1])[:5]}")


def peek(query: str, k: int = 5) -> None:
    coll = get_chroma_collection(reset=False)
    res = coll.query(query_texts=[query], n_results=k, include=["metadatas", "distances", "documents"])
    print(f"Top {k} for: {query!r}\n")
    for i, (meta, dist, doc) in enumerate(zip(res["metadatas"][0], res["distances"][0], res["documents"][0])):
        first_line = doc.splitlines()[3] if len(doc.splitlines()) > 3 else ""
        print(f"  {i + 1}. [{dist:.3f}] {meta['file']}::{meta['name']:<32} ({meta['kind']})")
        print(f"       {first_line[:100]}")


# ---------------------------------------------------------------------- cli

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else "")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_index = sub.add_parser("index", help="(re)build the index")
    p_index.add_argument("--include-tests", action="store_true",
                         help="also index httpx/tests/ (default: source only)")
    p_index.add_argument("--no-reset", action="store_true",
                         help="append to existing collection instead of dropping it first")
    sub.add_parser("stats", help="show collection stats")
    p_peek = sub.add_parser("peek", help="raw similarity search, no rerank")
    p_peek.add_argument("query", type=str)
    p_peek.add_argument("-k", type=int, default=5)
    args = p.parse_args()

    if args.cmd == "index":
        index(reset=not args.no_reset, include_tests=args.include_tests)
    elif args.cmd == "stats":
        stats()
    elif args.cmd == "peek":
        peek(args.query, k=args.k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
