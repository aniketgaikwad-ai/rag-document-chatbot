"""Document loading: extract plain text (with page numbers) from uploads.

Supports PDF (pypdf), DOCX (python-docx) and TXT/Markdown. The heavy
parsers are imported lazily so the rest of the app — and the test suite —
can run without them installed.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedDocumentError(ValueError):
    """Raised when an uploaded file type is not supported."""


class DocumentParseError(ValueError):
    """Raised when a supported file cannot be parsed or contains no text."""


@dataclass
class PageText:
    """Text extracted from one page (or the whole file for TXT/DOCX)."""

    source: str
    page: int | None  # 1-based page number for PDFs, None otherwise
    text: str


def _extension(filename: str) -> str:
    name = filename.lower()
    for ext in SUPPORTED_EXTENSIONS:
        if name.endswith(ext):
            return ext
    return ""


def extract_text(filename: str, content: bytes) -> list[PageText]:
    """Extract text from an uploaded document.

    Returns one :class:`PageText` per PDF page, or a single entry for
    DOCX/TXT. Raises :class:`UnsupportedDocumentError` for unknown types
    and :class:`DocumentParseError` for corrupt/empty files.
    """
    ext = _extension(filename)
    if not ext:
        raise UnsupportedDocumentError(
            f"Unsupported file type for '{filename}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not content:
        raise DocumentParseError(f"'{filename}' is empty.")

    if ext == ".pdf":
        pages = _extract_pdf(filename, content)
    elif ext == ".docx":
        pages = _extract_docx(filename, content)
    else:
        pages = _extract_text_file(filename, content)

    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise DocumentParseError(
            f"No extractable text found in '{filename}'. "
            "Scanned/image-only PDFs need OCR first, which this app does not do."
        )
    return pages


def _extract_pdf(filename: str, content: bytes) -> list[PageText]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on install
        raise DocumentParseError("pypdf is not installed; cannot read PDFs.") from exc
    try:
        reader = PdfReader(io.BytesIO(content))
        return [
            PageText(source=filename, page=i + 1, text=page.extract_text() or "")
            for i, page in enumerate(reader.pages)
        ]
    except Exception as exc:
        raise DocumentParseError(f"Could not parse PDF '{filename}': {exc}") from exc


def _extract_docx(filename: str, content: bytes) -> list[PageText]:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover - depends on install
        raise DocumentParseError(
            "python-docx is not installed; cannot read DOCX files."
        ) from exc
    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Could not parse DOCX '{filename}': {exc}") from exc
    paragraphs = [p.text for p in document.paragraphs]
    # Include table cell text too — handbooks/specs often hide facts in tables.
    for table in document.tables:
        for row in table.rows:
            paragraphs.extend(cell.text for cell in row.cells)
    return [PageText(source=filename, page=None, text="\n".join(paragraphs))]


def _extract_text_file(filename: str, content: bytes) -> list[PageText]:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return [PageText(source=filename, page=None, text=content.decode(encoding))]
        except UnicodeDecodeError:
            continue
    raise DocumentParseError(f"Could not decode '{filename}' as text.")
