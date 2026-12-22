"""Sentence Transformers embedding provider with lazy loading and normalization."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol implemented by embedding backends (and test fakes)."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return float32 matrix of shape (len(texts), dim)."""

    def embed_query(self, query: str) -> np.ndarray:
        """Return float32 vector of shape (dim,)."""


class SentenceTransformerEmbeddings:
    """Lazy-loading wrapper around SentenceTransformers with L2 normalization."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model: %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of documents as normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query as a normalized float32 vector."""
        vectors = self.embed_documents([query])
        return vectors[0]


@lru_cache(maxsize=2)
def get_embedding_provider(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformerEmbeddings:
    """Return cached embedding provider per model name."""
    return SentenceTransformerEmbeddings(model_name=model_name)

