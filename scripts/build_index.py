"""Ingest -> chunk -> embed -> FAISS index.

Usage (from the project root):
    python -m scripts.build_index
    python -m scripts.build_index --chunk-size 100 --overlap 20 --out "indexes/c100_o20"
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from rag import config
from rag.chunking import chunk_corpus
from rag.dense import build_index, save
from rag.embed import count_truncated, embed, load_model
from rag.ingest import load_corpus


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=config.DATA_RAW)
    p.add_argument("--out", type=Path, default=config.INDEX_DIR)
    p.add_argument("--model", default=config.EMBED_MODEL)
    p.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE_WORDS)
    p.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP_WORDS)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide per-file HF download chatter

    t0 = time.perf_counter()
    docs = load_corpus(args.raw)
    if not docs:
        raise SystemExit(f"No .pdf/.txt/.md files with text found in {args.raw}")
    chunks = chunk_corpus(docs, args.chunk_size, args.overlap)
    print(f"[1/3] {len(docs)} documents -> {len(chunks)} chunks "
          f"(size={args.chunk_size} words, overlap={args.overlap})  {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    model = load_model(args.model)
    texts = [c.text for c in chunks]
    truncated = count_truncated(model, texts)
    vectors = embed(model, texts)
    print(f"[2/3] embedded {vectors.shape[0]} x {vectors.shape[1]} with {args.model}  "
          f"{time.perf_counter() - t1:.2f}s")
    if truncated:
        print(f"      WARNING: {truncated} chunks exceed {model.max_seq_length} tokens and were "
              f"truncated. Lower --chunk-size.")

    index = build_index(vectors)
    save(args.out, index, chunks, {
        "model": args.model, "dim": int(vectors.shape[1]), "chunk_size": args.chunk_size,
        "overlap": args.overlap, "n_docs": len(docs), "n_chunks": len(chunks),
    })
    print(f"[3/3] saved index ({vectors.nbytes / 1024:.1f} KiB of vectors) to {args.out}")


if __name__ == "__main__":
    main()
