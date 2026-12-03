"""Document ingestion: load PDF / TXT / MD files and normalise their text.

The cleaned `Document.text` is the single source of truth: chunk offsets and
(later) benchmark evidence spans all refer to positions in this string.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
log = logging.getLogger(__name__)


@dataclass
class Document:
    doc_id: str  # path relative to the raw-data folder, '/'-separated
    text: str  # cleaned text
    page_starts: list[int] = field(default_factory=list)  # PDF only: char offset of each page


def clean_text(text: str) -> str:
    """Collapse runs of spaces and blank lines; keep paragraph breaks."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(path: Path, root: Path) -> Document:
    """Read one file into a Document. Raises on unreadable files."""
    doc_id = path.relative_to(root).as_posix()
    if path.suffix.lower() == ".pdf":
        pages = [clean_text(p.extract_text() or "") for p in PdfReader(path).pages]
        page_starts, pos = [], 0
        for page in pages:
            page_starts.append(pos)
            pos += len(page) + 2  # +2 for the "\n\n" page separator
        return Document(doc_id, "\n\n".join(pages), page_starts)
    return Document(doc_id, clean_text(path.read_text(encoding="utf-8", errors="replace")))


def load_corpus(root: Path) -> list[Document]:
    """Load every supported file under `root`, skipping unreadable/empty ones."""
    if not root.is_dir():
        raise FileNotFoundError(f"Raw data folder not found: {root}")
    docs = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            doc = load_document(path, root)
        except Exception as exc:  # one corrupt PDF must not abort the whole build
            log.warning("Skipping %s: %s", path.name, exc)
            continue
        if not doc.text:
            log.warning("Skipping %s: no extractable text (scanned PDF?)", path.name)
            continue
        docs.append(doc)
    return docs
