"""Embedding generation with Sentence Transformers."""
from __future__ import annotations

from rag import config  # noqa: F401  (sets HF_HOME before HF libraries load)

import numpy as np
from sentence_transformers import SentenceTransformer


def load_model(name: str = config.EMBED_MODEL, device: str = "cpu") -> SentenceTransformer:
    return SentenceTransformer(name, device=device)


def embed(model: SentenceTransformer, texts: list[str],
          batch_size: int = config.EMBED_BATCH_SIZE) -> np.ndarray:
    """Encode texts into L2-normalised float32 vectors, shape (n, dim).

    Normalising makes inner product == cosine similarity, which is what the
    FAISS IndexFlatIP in rag.dense relies on.
    """
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > batch_size,
    )
    return vectors.astype(np.float32)


def count_truncated(model: SentenceTransformer, texts: list[str]) -> int:
    """How many texts exceed the model's max input length (their tails are silently dropped)."""
    lengths = [len(ids) for ids in model.tokenizer(texts)["input_ids"]]
    return sum(n > model.max_seq_length for n in lengths)
