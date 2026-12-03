"""Dense retrieval: exact FAISS inner-product index plus chunk metadata on disk.

Layout of an index directory:
    index.faiss    serialized FAISS index (row i  <->  chunks.jsonl line i)
    chunks.jsonl   one Chunk per line
    manifest.json  model name + chunking params used to build it
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rag.chunking import Chunk
from rag.embed import embed


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Exact (brute-force) search. ANN indexes come in Milestone 6."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save(out_dir: Path, index: faiss.Index, chunks: list[Chunk], manifest: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Serialize through Python I/O: faiss.write_index uses C fopen, which can
    # fail on Windows for non-ASCII paths.
    (out_dir / "index.faiss").write_bytes(faiss.serialize_index(index).tobytes())
    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load(index_dir: Path) -> tuple[faiss.Index, list[Chunk], dict]:
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(f"No index in {index_dir}. Run scripts.build_index first.")
    index = faiss.deserialize_index(np.frombuffer((index_dir / "index.faiss").read_bytes(), dtype=np.uint8))
    with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    if index.ntotal != len(chunks):
        raise ValueError(f"Index has {index.ntotal} vectors but {len(chunks)} chunks: rebuild it.")
    return index, chunks, manifest


def search(index: faiss.Index, chunks: list[Chunk], model: SentenceTransformer,
           query: str, k: int) -> list[tuple[float, Chunk]]:
    """Return the top-k (cosine score, chunk) pairs, best first."""
    scores, ids = index.search(embed(model, [query]), k)
    return [(float(s), chunks[i]) for s, i in zip(scores[0], ids[0]) if i != -1]
