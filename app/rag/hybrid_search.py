"""BM25 keyword retrieval and Reciprocal Rank Fusion (RRF) hybrid search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi, BM25Plus

from app.rag.chunking import TextChunk
from app.rag.vector_store import FAISSVectorStore

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer suitable for BM25."""
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedCandidate:
    """Candidate chunk returned by semantic, BM25, or hybrid retrieval."""

    chunk: TextChunk
    score: float
    retrieval_method: str
    semantic_rank: int | None = None
    bm25_rank: int | None = None
    semantic_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "text": self.chunk.text,
            "source_filename": self.chunk.source_filename,
            "page_number": self.chunk.page_number,
            "subject": self.chunk.subject,
            "topic": self.chunk.topic,
            "score": round(self.score, 6),
            "retrieval_method": self.retrieval_method,
            "semantic_rank": self.semantic_rank,
            "bm25_rank": self.bm25_rank,
            "semantic_score": round(self.semantic_score, 6)
            if self.semantic_score is not None
            else None,
            "bm25_score": round(self.bm25_score, 6) if self.bm25_score is not None else None,
            "rerank_score": round(self.rerank_score, 6)
            if self.rerank_score is not None
            else None,
        }


class BM25Retriever:
    """In-memory BM25 keyword retriever synced with FAISS chunks.

    Uses BM25Plus for small corpora (<= 4 chunks) where standard BM25Okapi IDF
    collapses to 0.0 for terms appearing in half the documents, and BM25Okapi
    otherwise.
    """

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        self._bm25: BM25Okapi | BM25Plus | None = None
        self._corpus_token_sets: list[set[str]] = []

    @property
    def is_ready(self) -> bool:
        return self._bm25 is not None and len(self._chunks) > 0

    def build(self, chunks: list[TextChunk]) -> None:
        self._chunks = list(chunks)
        if not chunks:
            self._bm25 = None
            self._corpus_token_sets = []
            return
        corpus = [tokenize(f"{c.subject} {c.topic or ''} {c.text}") for c in chunks]
        self._corpus_token_sets = [set(doc) for doc in corpus]
        self._bm25 = BM25Plus(corpus) if len(chunks) <= 4 else BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 12) -> list[tuple[TextChunk, float]]:
        if not self.is_ready or self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        q_set = set(tokens)
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: float(scores[i]), reverse=True
        )
        results: list[tuple[TextChunk, float]] = []
        for i in ranked_indices:
            if len(results) >= top_k:
                break
            score = float(scores[i])
            if score > 0.0 and (q_set & self._corpus_token_sets[i]):
                results.append((self._chunks[i], score))
        return results


def reciprocal_rank_fusion(
    semantic_results: list[tuple[TextChunk, float]],
    bm25_results: list[tuple[TextChunk, float]],
    top_k: int = 12,
    rrf_k: int = 60,
) -> list[RetrievedCandidate]:
    """Fuse FAISS semantic and BM25 keyword rankings using Reciprocal Rank Fusion."""
    fused: dict[str, RetrievedCandidate] = {}

    for rank, (chunk, score) in enumerate(semantic_results, start=1):
        rrf_contrib = 1.0 / (rrf_k + rank)
        fused[chunk.chunk_id] = RetrievedCandidate(
            chunk=chunk,
            score=rrf_contrib,
            retrieval_method="hybrid_rrf",
            semantic_rank=rank,
            semantic_score=score,
        )

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        rrf_contrib = 1.0 / (rrf_k + rank)
        if chunk.chunk_id in fused:
            entry = fused[chunk.chunk_id]
            entry.score += rrf_contrib
            entry.bm25_rank = rank
            entry.bm25_score = score
        else:
            fused[chunk.chunk_id] = RetrievedCandidate(
                chunk=chunk,
                score=rrf_contrib,
                retrieval_method="hybrid_rrf",
                bm25_rank=rank,
                bm25_score=score,
            )

    ordered = sorted(fused.values(), key=lambda c: c.score, reverse=True)
    return ordered[:top_k]


class HybridRetriever:
    """Combines FAISS semantic search and BM25 keyword search via RRF."""

    def __init__(self, vector_store: FAISSVectorStore) -> None:
        self.vector_store = vector_store
        self.bm25 = BM25Retriever()
        if vector_store.is_ready:
            self.bm25.build(vector_store.chunks)

    def sync_bm25(self) -> None:
        """Rebuild BM25 index to match the current vector store chunks."""
        self.bm25.build(self.vector_store.chunks)

    def search(
        self,
        query: str,
        top_k: int = 12,
        method: str = "hybrid_rrf",
        rrf_k: int = 60,
    ) -> list[RetrievedCandidate]:
        """Search using 'hybrid_rrf', 'semantic', or 'bm25'."""
        if method == "semantic":
            sem = self.vector_store.search(query, top_k=top_k)
            return [
                RetrievedCandidate(
                    chunk=chunk,
                    score=score,
                    retrieval_method="semantic",
                    semantic_rank=rank,
                    semantic_score=score,
                )
                for rank, (chunk, score) in enumerate(sem, start=1)
            ]

        if method == "bm25":
            kw = self.bm25.search(query, top_k=top_k)
            return [
                RetrievedCandidate(
                    chunk=chunk,
                    score=score,
                    retrieval_method="bm25",
                    bm25_rank=rank,
                    bm25_score=score,
                )
                for rank, (chunk, score) in enumerate(kw, start=1)
            ]

        sem = self.vector_store.search(query, top_k=top_k)
        kw = self.bm25.search(query, top_k=top_k)
        return reciprocal_rank_fusion(sem, kw, top_k=top_k, rrf_k=rrf_k)

