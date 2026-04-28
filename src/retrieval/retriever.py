"""
Two-stage retriever:
Stage 1 — Dense retrieval via FAISS (fast, approximate)
Stage 2 — Cross-encoder reranking (slow, precise)

This two-stage approach gives near-perfect precision at
reasonable latency — the same pattern used in production RAG systems.
"""
import time
from typing import List, Tuple
from src.ingestion.pdf_loader import Document
from src.embeddings.hf_embeddings import BGEEmbeddings
from src.embeddings.vector_store import FAISSVectorStore
from src.utils import get_logger

logger = get_logger(__name__)


class DenseRetriever:
    """Stage 1 — fast FAISS search."""

    def __init__(self, vector_store: FAISSVectorStore, embeddings: BGEEmbeddings):
        self.vector_store = vector_store
        self.embeddings   = embeddings

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        t0            = time.perf_counter()
        query_emb     = self.embeddings.embed_query(query)
        results       = self.vector_store.search(query_emb, top_k=top_k)
        elapsed_ms    = (time.perf_counter() - t0) * 1000

        logger.debug(f"Dense retrieval: {len(results)} results in {elapsed_ms:.1f}ms")
        return results
