"""Tests for ingestion and chunking."""
import pytest
from src.ingestion.chunker import chunk_document
from src.ingestion.pdf_loader import Document


def make_doc(text: str, dtype: str = "text") -> Document:
    return Document(content=text, doc_type=dtype, source="test.pdf", page=1)


def test_short_doc_not_chunked():
    doc    = make_doc("Short text.")
    chunks = chunk_document(doc, chunk_size=512)
    assert len(chunks) == 1
    assert chunks[0].content == "Short text."


def test_long_doc_chunked():
    long_text = "This is a sentence. " * 100   # ~2000 chars
    doc    = make_doc(long_text)
    chunks = chunk_document(doc, chunk_size=512, overlap=64)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.content) <= 600   # some slack for boundary detection


def test_table_not_chunked():
    table_text = "| Col1 | Col2 |\n|---|---|\n| A | B |" * 20
    doc    = make_doc(table_text, dtype="table")
    chunks = chunk_document(doc, chunk_size=50)
    assert len(chunks) == 1   # tables are never split


def test_chunk_metadata():
    long_text = "Word " * 300
    doc    = make_doc(long_text)
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    for i, c in enumerate(chunks):
        assert c.metadata["chunk_idx"] == i
        assert c.source == "test.pdf"
