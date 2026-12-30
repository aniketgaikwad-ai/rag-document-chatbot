import pytest

from app.chunking import chunk_pages, split_text
from app.documents import PageText


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", chunk_size=100, chunk_overlap=10) == [
        "Hello world."
    ]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n  ") == []


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = split_text(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)


def test_overlap_carries_context():
    text = " ".join(f"sentence{i}." for i in range(60))
    chunks = split_text(text, chunk_size=200, chunk_overlap=60)
    assert len(chunks) > 1
    # The start of a later chunk repeats words from the previous chunk.
    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert first_words & second_words


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=100, chunk_overlap=100)


def test_chunk_pages_preserves_metadata():
    pages = [
        PageText(source="handbook.pdf", page=1, text="Leave policy details. " * 20),
        PageText(source="handbook.pdf", page=2, text="Remote work rules. " * 20),
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)
    assert chunks
    assert {c.source for c in chunks} == {"handbook.pdf"}
    assert {c.page for c in chunks} == {1, 2}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
