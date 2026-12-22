"""Lightweight Cross-Encoder reranker for retrieved syllabus candidates."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Protocol

from app.rag.hybrid_search import RetrievedCandidate

logger = logging.getLogger(__name__)


class RerankerProtocol(Protocol):
    """Protocol implemented by rerankers (and test fakes)."""

    model_name: str

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedCandidate],
        top_k: int = 4,
    ) -> list[RetrievedCandidate]:
        """Sort candidates by relevance and return top_k."""


class CrossEncoderReranker:
    """Lazy-loading SentenceTransformers CrossEncoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading cross-encoder reranker: %s", self.model_name)
                    self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedCandidate],
        top_k: int = 4,
    ) -> list[RetrievedCandidate]:
        """Score (query, passage) pairs with the cross-encoder and sort descending."""
        if not candidates:
            return []
        model = self._load_model()
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = model.predict(pairs, show_progress_bar=False)

        scored: list[RetrievedCandidate] = []
        for candidate, raw_score in zip(candidates, scores, strict=False):
            candidate.rerank_score = float(raw_score)
            scored.append(candidate)

        scored.sort(
            key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"),
            reverse=True,
        )
        return scored[:top_k]


@lru_cache(maxsize=2)
def get_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> CrossEncoderReranker:
    """Return cached cross-encoder reranker instance."""
    return CrossEncoderReranker(model_name=model_name)

