import pytest

from rag.chunking import chunk_document
from rag.ingest import Document, clean_text


def make_doc(n_words: int) -> Document:
    return Document("t.md", " ".join(f"w{i}" for i in range(n_words)))


def test_offsets_point_back_into_document():
    doc = make_doc(37)
    for c in chunk_document(doc, size=10, overlap=3):
        assert doc.text[c.start:c.end] == c.text


def test_every_word_covered_and_overlap_respected():
    doc = make_doc(37)
    chunks = chunk_document(doc, size=10, overlap=3)
    words = [c.text.split() for c in chunks]
    assert words[0][0] == "w0" and words[-1][-1] == "w36"
    for a, b in zip(words, words[1:]):
        assert a[-3:] == b[:3]  # exactly `overlap` shared words


def test_no_redundant_tail_chunk():
    # 10 words, size 10: one chunk, not a second chunk that is a subset of the first
    assert len(chunk_document(make_doc(10), size=10, overlap=3)) == 1


def test_short_and_empty_documents():
    assert len(chunk_document(make_doc(4), size=10, overlap=3)) == 1
    assert chunk_document(Document("e.md", ""), size=10, overlap=3) == []


@pytest.mark.parametrize("size,overlap", [(10, 10), (10, -1), (0, 0)])
def test_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_document(make_doc(5), size, overlap)


def test_page_assignment():
    doc = Document("p.pdf", "aaa bbb\n\nccc ddd", page_starts=[0, 9])
    chunks = chunk_document(doc, size=2, overlap=0)
    assert [c.page for c in chunks] == [1, 2]


def test_clean_text_collapses_whitespace():
    assert clean_text("a  \t b\n\n\n\nc \n d") == "a b\n\nc\nd"
