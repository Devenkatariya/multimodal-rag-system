"""Tests for embeddings and vector store."""
import numpy as np
import pytest
from src.ingestion.pdf_loader import Document
from src.embeddings.vector_store import FAISSVectorStore


def make_docs(n: int):
    return [Document(content=f"Document {i} about topic {i}.",
                     doc_type="text", source="test.pdf", page=i)
            for i in range(n)]


def test_faiss_add_and_search():
    store = FAISSVectorStore(dimension=4)
    docs  = make_docs(5)
    embs  = np.random.rand(5, 4).astype(np.float32)
    # Normalize for inner product
    embs  = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    store.add_documents(docs, embs)
    assert store.total_documents == 5

    query = embs[0]
    results = store.search(query, top_k=3)
    assert len(results) == 3
    assert all(isinstance(r[0], Document) for r in results)
    assert all(isinstance(r[1], float) for r in results)


def test_faiss_empty_search():
    store   = FAISSVectorStore(dimension=4)
    query   = np.random.rand(4).astype(np.float32)
    results = store.search(query, top_k=5)
    assert results == []


def test_faiss_save_and_load(tmp_path):
    store = FAISSVectorStore(dimension=4)
    docs  = make_docs(3)
    embs  = np.random.rand(3, 4).astype(np.float32)
    embs  = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    store.add_documents(docs, embs)
    store.save(str(tmp_path))

    loaded = FAISSVectorStore.load(str(tmp_path))
    assert loaded.total_documents == 3
    assert loaded.documents[0].content == docs[0].content
