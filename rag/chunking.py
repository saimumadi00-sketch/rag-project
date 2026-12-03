"""Fixed-size sliding-window chunking with overlap.

Each chunk records [start, end) character offsets into its Document.text, so
relevance labels can be stored as spans and re-mapped to chunks under any
chunking configuration.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

from rag.ingest import Document


@dataclass
class Chunk:
    chunk_id: str  # "<doc_id>#<n>": only stable for ONE chunking config
    doc_id: str
    start: int  # inclusive char offset into Document.text
    end: int  # exclusive
    text: str
    page: int | None = None  # 1-based PDF page where the chunk starts


def chunk_document(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Split a document into windows of `size` words, sliding by size - overlap."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"Need size > 0 and 0 <= overlap < size, got {size=}, {overlap=}")
    words = [m.span() for m in re.finditer(r"\S+", doc.text)]
    step = size - overlap
    chunks = []
    for n, first in enumerate(range(0, len(words), step)):
        window = words[first:first + size]
        start, end = window[0][0], window[-1][1]
        page = bisect_right(doc.page_starts, start) if doc.page_starts else None
        chunks.append(Chunk(f"{doc.doc_id}#{n}", doc.doc_id, start, end, doc.text[start:end], page))
        if first + size >= len(words):  # last window reached the end; next would be a pure subset
            break
    return chunks


def chunk_corpus(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [c for doc in docs for c in chunk_document(doc, size, overlap)]
