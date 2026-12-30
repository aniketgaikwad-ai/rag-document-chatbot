import io

import pytest

from app.documents import (
    DocumentParseError,
    UnsupportedDocumentError,
    extract_text,
)


def test_extract_txt():
    pages = extract_text("notes.txt", b"Hello RAG world.")
    assert len(pages) == 1
    assert pages[0].text == "Hello RAG world."
    assert pages[0].page is None
    assert pages[0].source == "notes.txt"


def test_extract_markdown():
    pages = extract_text("readme.md", b"# Title\n\nSome content.")
    assert "Some content." in pages[0].text


def test_unsupported_extension_rejected():
    with pytest.raises(UnsupportedDocumentError):
        extract_text("photo.png", b"not a document")


def test_empty_file_rejected():
    with pytest.raises(DocumentParseError):
        extract_text("empty.txt", b"")


def test_whitespace_only_file_rejected():
    with pytest.raises(DocumentParseError):
        extract_text("blank.txt", b"   \n\n  ")


def test_corrupt_pdf_rejected():
    with pytest.raises(DocumentParseError):
        extract_text("broken.pdf", b"this is not a pdf at all")


def test_extract_docx():
    docx = pytest.importorskip("docx")
    buffer = io.BytesIO()
    document = docx.Document()
    document.add_paragraph("Employees receive 18 days of annual leave.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Sick leave"
    table.rows[0].cells[1].text = "10 days"
    document.save(buffer)

    pages = extract_text("handbook.docx", buffer.getvalue())
    assert "18 days of annual leave" in pages[0].text
    assert "Sick leave" in pages[0].text  # table text is included


def test_extract_pdf():
    pypdf = pytest.importorskip("pypdf")
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    # A blank page has no text, so extraction must fail clearly rather
    # than silently indexing nothing.
    with pytest.raises(DocumentParseError):
        extract_text("blank.pdf", buffer.getvalue())
    assert pypdf is not None
