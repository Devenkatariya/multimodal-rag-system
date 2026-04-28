"""
HuggingFace BGE embeddings — best free embedding model for RAG.
BAAI/bge-base-en-v1.5 outperforms OpenAI ada-002 on BEIR benchmark.
"""
import torch
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from src.utils import get_logger, DEVICE

logger = get_logger(__name__)


class BGEEmbeddings:
    """
    Wraps BAAI/bge-base-en-v1.5 for document and query embedding.

    Key detail: BGE requires a special instruction prefix for queries
    (not for documents). This is critical for retrieval quality.
    """
    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        device: str = "auto",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device     = DEVICE if device == "auto" else device

        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model ready | dim={self.dimension} | device={self.device}")

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed a list of document chunks — NO instruction prefix."""
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query — WITH instruction prefix for BGE."""
        instructed = self.QUERY_INSTRUCTION + query
        embedding  = self.model.encode(
            [instructed],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embedding[0].astype(np.float32)

    def embed_queries(self, queries: List[str]) -> np.ndarray:
        """Embed multiple queries with instruction prefix."""
        instructed = [self.QUERY_INSTRUCTION + q for q in queries]
        return self.embed_documents(instructed)
