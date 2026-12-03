"""Query a dense index and print the top-k chunks for manual inspection.

Usage (from the project root):
    python -m scripts.search "what does error E-42 mean?"
    python -m scripts.search            # interactive: blank line to quit
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from rag import config
from rag.dense import load, search
from rag.embed import load_model


def show(results, elapsed_ms: float) -> None:
    print(f"--- {len(results)} results in {elapsed_ms:.1f} ms ---")
    for rank, (score, c) in enumerate(results, 1):
        where = f"{c.doc_id} p.{c.page}" if c.page else c.doc_id
        preview = c.text[:300].replace("\n", " ")
        print(f"#{rank}  score={score:.4f}  [{c.chunk_id}]  {where}  chars {c.start}-{c.end}\n    {preview}...\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query", nargs="*")
    p.add_argument("--index", type=Path, default=config.INDEX_DIR)
    p.add_argument("-k", type=int, default=config.TOP_K)
    args = p.parse_args()

    index, chunks, manifest = load(args.index)
    model = load_model(manifest["model"])  # the query MUST use the model the index was built with
    print(f"Loaded {manifest['n_chunks']} chunks, model={manifest['model']}")

    queries = [" ".join(args.query)] if args.query else iter(lambda: input("query> ").strip(), "")
    for q in queries:
        t = time.perf_counter()
        results = search(index, chunks, model, q, args.k)
        show(results, (time.perf_counter() - t) * 1000)


if __name__ == "__main__":
    main()
