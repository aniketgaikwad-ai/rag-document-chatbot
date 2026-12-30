"""Text chunking for the RAG pipeline.

A small recursive character splitter (same idea as LangChain's
``RecursiveCharacterTextSplitter``): try to split on paragraph breaks,
then lines, then sentences, then words, keeping chunks under
``chunk_size`` characters with ``chunk_overlap`` characters of overlap
so context is not lost at chunk boundaries.

Implemented locally with no third-party dependencies so chunking
behaviour is fully unit-testable; chunks carry source/page metadata
through to citations.
"""

from __future__ import annotations

from dataclasses import dataclass

from .documents import PageText

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None
    chunk_index: int  # position within its document


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` chars."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    pieces = _recursive_split(text, chunk_size, _SEPARATORS)
    return _merge_with_overlap(pieces, chunk_size, chunk_overlap)


def chunk_pages(
    pages: list[PageText], chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Chunk]:
    """Chunk every page, preserving source/page metadata for citations."""
    chunks: list[Chunk] = []
    index = 0
    for page in pages:
        for piece in split_text(page.text, chunk_size, chunk_overlap):
            chunks.append(
                Chunk(text=piece, source=page.source, page=page.page, chunk_index=index)
            )
            index += 1
    return chunks


def _recursive_split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    separator = separators[-1]
    for candidate in separators:
        if candidate and candidate in text:
            separator = candidate
            break
    if not separator:
        # No usable separator: hard-split into chunk_size slices.
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    parts = text.split(separator)
    pieces: list[str] = []
    remaining = separators[separators.index(separator) + 1 :]
    for part in parts:
        if not part:
            continue
        if len(part) <= chunk_size:
            pieces.append(part)
        else:
            pieces.extend(_recursive_split(part, chunk_size, remaining or [""]))
    return pieces


def _merge_with_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current.strip())
        # Start the next chunk with the tail of the previous one (overlap),
        # trimmed to a word boundary where possible.
        tail = current[-chunk_overlap:] if chunk_overlap and current else ""
        if " " in tail:
            tail = tail[tail.index(" ") + 1 :]
        current = f"{tail}\n{piece}" if tail else piece
        # A single piece can still exceed chunk_size after overlap is added;
        # in that case drop the overlap rather than emit an oversized chunk.
        if len(current) > chunk_size:
            current = piece
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]
