"""
Cross-encoder reranker — takes top-k candidates from dense retrieval
and reranks them with a more precise relevance model.

Cross-encoders see both query and document together (unlike bi-encoders
used for retrieval), giving much better relevance scoring at the cost of speed.
"""
import time
import numpy as np
from typing import List, Tuple
from src.ingestion.pdf_loader import Document
from src.embeddings.vector_store import FAISSVectorStore
from src.embeddings.hf_embeddings import BGEEmbeddings
from src.utils import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker:
    """
    Uses ms-marco-MiniLM cross-encoder for precise reranking.
    Takes ~50ms per candidate on GPU — used only on top-k (not full corpus).
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name, max_length=512)
        logger.info("Cross-encoder ready")

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        """
        Rerank candidates using cross-encoder scores.
        Returns top_k results sorted by reranker score.
        """
        if not candidates:
            return []

        t0 = time.perf_counter()
        pairs  = [(query, doc.content) for doc, _ in candidates]
        scores = self.model.predict(pairs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        reranked = sorted(
            [(doc, float(score)) for (doc, _), score in zip(candidates, scores)],
            key=lambda x: x[1],
            reverse=True,
        )

        logger.debug(f"Reranking: {len(candidates)} → {top_k} in {elapsed_ms:.1f}ms")
        return reranked[:top_k]


class HybridRetriever:
    """
    Full two-stage retrieval pipeline:
    Dense FAISS retrieval → Cross-encoder reranking
    """

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embeddings: BGEEmbeddings,
        reranker: CrossEncoderReranker,
        top_k_dense:  int = 10,
        top_k_final:  int = 5,
    ):
        from src.retrieval.retriever import DenseRetriever
        self.dense_retriever = DenseRetriever(vector_store, embeddings)
        self.reranker        = reranker
        self.top_k_dense     = top_k_dense
        self.top_k_final     = top_k_final

    def retrieve(self, query: str) -> List[Tuple[Document, float]]:
        """Full pipeline: dense → rerank → return top_k_final."""
        t0 = time.perf_counter()

        # Stage 1 — Dense retrieval
        candidates = self.dense_retriever.retrieve(query, top_k=self.top_k_dense)

        # Stage 2 — Rerank
        results = self.reranker.rerank(query, candidates, top_k=self.top_k_final)

        total_ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Hybrid retrieval complete: {len(results)} results in {total_ms:.1f}ms")
        return results
