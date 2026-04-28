"""
FAISS vector store — stores and retrieves document embeddings.
Supports flat L2 index (exact search) for datasets up to ~100k chunks.
"""
import os
import json
import numpy as np
import faiss
from typing import List, Tuple, Optional
from src.ingestion.pdf_loader import Document
from src.utils import get_logger

logger = get_logger(__name__)


class FAISSVectorStore:
    """
    In-memory FAISS index with document metadata storage.
    Supports add, search, save, and load operations.
    """

    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.index     = faiss.IndexFlatIP(dimension)   # Inner product (cosine on normalized vecs)
        self.documents: List[Document] = []
        logger.info(f"FAISS index initialized | dim={dimension} | type=FlatIP")

    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> None:
        """Add documents and their embeddings to the index."""
        assert len(documents) == len(embeddings), "Mismatch between documents and embeddings"
        assert embeddings.shape[1] == self.dimension, f"Expected dim {self.dimension}, got {embeddings.shape[1]}"

        self.index.add(embeddings)
        self.documents.extend(documents)
        logger.info(f"Added {len(documents)} documents | Total: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[Document, float]]:
        """
        Search for top_k most similar documents.
        Returns list of (Document, score) tuples sorted by score descending.
        """
        if self.index.ntotal == 0:
            logger.warning("Vector store is empty — no documents indexed yet.")
            return []

        query = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.documents[idx], float(score)))

        return results

    def save(self, persist_dir: str) -> None:
        """Persist index and documents to disk."""
        os.makedirs(persist_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(persist_dir, "index.faiss"))

        # Serialize documents to JSON
        docs_data = [
            {"content": d.content, "doc_type": d.doc_type,
             "source": d.source, "page": d.page, "metadata": d.metadata}
            for d in self.documents
        ]
        with open(os.path.join(persist_dir, "documents.json"), "w") as f:
            json.dump(docs_data, f, indent=2)

        logger.info(f"Vector store saved to '{persist_dir}' ({self.index.ntotal} vectors)")

    @classmethod
    def load(cls, persist_dir: str) -> "FAISSVectorStore":
        """Load a persisted vector store from disk."""
        index = faiss.read_index(os.path.join(persist_dir, "index.faiss"))
        with open(os.path.join(persist_dir, "documents.json")) as f:
            docs_data = json.load(f)

        store = cls(dimension=index.d)
        store.index = index
        store.documents = [
            Document(content=d["content"], doc_type=d["doc_type"],
                     source=d["source"], page=d["page"], metadata=d["metadata"])
            for d in docs_data
        ]
        logger.info(f"Vector store loaded from '{persist_dir}' ({index.ntotal} vectors)")
        return store

    @property
    def total_documents(self) -> int:
        return self.index.ntotal
