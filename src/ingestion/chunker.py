"""
Text chunker — splits large Documents into smaller overlapping chunks.
Respects sentence boundaries using spaCy when available.
"""
from typing import List
from .pdf_loader import Document
from src.utils import get_logger

logger = get_logger(__name__)


def chunk_document(doc: Document, chunk_size: int = 512, overlap: int = 64) -> List[Document]:
    """
    Split a Document into overlapping chunks.
    Tables and short image docs are kept as-is (not split).
    """
    # Don't split tables or short docs
    if doc.doc_type in ("table", "image") or len(doc.content) <= chunk_size:
        return [doc]

    text   = doc.content
    chunks = []
    start  = 0
    idx    = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to break at sentence boundary (period + space)
        if end < len(text):
            boundary = text.rfind(". ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Document(
                content=chunk_text,
                doc_type=doc.doc_type,
                source=doc.source,
                page=doc.page,
                metadata={**doc.metadata, "chunk_idx": idx, "chunk_start": start},
            ))
        start = max(start + 1, end - overlap)
        idx  += 1

    logger.debug(f"Chunked '{doc.source}' p{doc.page} → {len(chunks)} chunks")
    return chunks


def chunk_documents(docs: List[Document], chunk_size: int = 512, overlap: int = 64) -> List[Document]:
    """Chunk a list of Documents."""
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    logger.info(f"Chunking complete: {len(docs)} docs → {len(all_chunks)} chunks")
    return all_chunks
