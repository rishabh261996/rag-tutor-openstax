import pytest

from rag_tutor.chunking import fixed_window_chunks, paragraph_chunks


def test_fixed_window_creates_overlapping_chunks():
    pages = [{"page": 3, "text": " ".join(f"word{i}" for i in range(11))}]
    chunks = fixed_window_chunks(pages, chunk_size=6, overlap=2)
    assert len(chunks) == 3
    assert chunks[0].page == 3
    assert chunks[0].strategy == "fixed"
    assert "word4" in chunks[1].text


def test_fixed_window_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        fixed_window_chunks([], chunk_size=5, overlap=5)


def test_paragraph_chunking_preserves_paragraphs():
    pages = [{"page": 1, "text": "First paragraph has words.\n\nSecond paragraph has words."}]
    chunks = paragraph_chunks(pages, max_words=10)
    assert len(chunks) == 1
    assert "\n\n" in chunks[0].text
    assert chunks[0].strategy == "paragraph"


def test_paragraph_chunking_splits_oversized_paragraph():
    pages = [{"page": 2, "text": "one two three four five six seven"}]
    chunks = paragraph_chunks(pages, max_words=3)
    assert [chunk.text for chunk in chunks] == ["one two three", "four five six", "seven"]
