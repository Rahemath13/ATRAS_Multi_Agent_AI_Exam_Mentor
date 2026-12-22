"""High-level RAG service coordinating ingestion, indexing, hybrid search, and reranking."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.repository import register_syllabus_document
from app.rag.chunking import TextChunk, chunk_pages
from app.rag.embeddings import EmbeddingProvider, get_embedding_provider
from app.rag.hybrid_search import HybridRetriever, RetrievedCandidate
from app.rag.pdf_loader import (
    compute_sha256,
    infer_subject_from_filename,
    load_pdf,
    load_syllabus_directory,
    sanitize_filename,
    validate_pdf_bytes,
)
from app.rag.reranker import RerankerProtocol, get_reranker
from app.rag.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)


class RAGService:
    """Manages syllabus ingestion, persistent FAISS/BM25 indexes, and reranked search."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        reranker: RerankerProtocol | None = None,
        auto_load: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_provider = embedding_provider or get_embedding_provider(
            self.settings.embedding_model
        )
        self.reranker = reranker or get_reranker(self.settings.reranker_model)
        self.vector_store = FAISSVectorStore(
            index_dir=self.settings.resolved_faiss_index_dir,
            embedding_provider=self.embedding_provider,
        )
        self.hybrid_retriever = HybridRetriever(self.vector_store)
        self._lock = threading.RLock()

        if auto_load:
            self.load_existing_index()

    @property
    def is_indexed(self) -> bool:
        return self.vector_store.is_ready

    @property
    def chunk_count(self) -> int:
        return len(self.vector_store.chunks)

    def load_existing_index(self) -> bool:
        """Load persisted FAISS index and sync BM25."""
        with self._lock:
            loaded = self.vector_store.load()
            if loaded:
                self.hybrid_retriever.sync_bm25()
            return loaded

    def ingest_uploaded_pdf(
        self,
        filename: str,
        content: bytes,
        subject: str | None = None,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Validate, save, parse, and rebuild index with an uploaded syllabus PDF."""
        validate_pdf_bytes(
            content=content,
            filename=filename,
            max_size_bytes=self.settings.max_upload_size_bytes,
        )
        safe_name = sanitize_filename(filename)
        resolved_subject = (subject or "").strip() or infer_subject_from_filename(filename)
        sha256 = compute_sha256(content)

        target_dir = self.settings.resolved_data_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = (target_dir / safe_name).resolve()
        if target_dir.resolve() not in target_path.parents:
            raise ValueError("Resolved upload path escapes syllabus directory.")

        with self._lock:
            target_path.write_bytes(content)
            # Load the newly uploaded PDF for its page/chunk counts
            pages, pdf_summary = load_pdf(
                target_path,
                subject=resolved_subject,
                display_filename=safe_name,
            )
            doc_chunks = chunk_pages(
                pages,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            if db is not None:
                register_syllabus_document(
                    db=db,
                    original_filename=Path(filename).name,
                    stored_filename=safe_name,
                    subject=resolved_subject,
                    page_count=pdf_summary["page_count"],
                    chunk_count=len(doc_chunks),
                    file_size_bytes=len(content),
                    sha256_hash=sha256,
                )

            subject_map = {safe_name: resolved_subject}
            rebuild_summary = self.rebuild_index(subject_map=subject_map)

        return {
            "original_filename": Path(filename).name,
            "stored_filename": safe_name,
            "subject": resolved_subject,
            "page_count": pdf_summary["page_count"],
            "non_empty_pages": pdf_summary["non_empty_pages"],
            "document_chunks": len(doc_chunks),
            "file_size_bytes": len(content),
            "sha256_hash": sha256,
            "index": rebuild_summary,
        }

    def rebuild_index(
        self,
        subject_map: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Rebuild FAISS and BM25 indexes from all PDFs in the syllabus directory."""
        with self._lock:
            pages, summaries = load_syllabus_directory(
                self.settings.resolved_data_dir,
                subject_map=subject_map,
            )
            chunks: list[TextChunk] = chunk_pages(
                pages,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            manifest = self.vector_store.build(chunks, save=True)
            self.hybrid_retriever.sync_bm25()
            return {
                "documents_indexed": len(summaries),
                "pages_loaded": len(pages),
                "chunks_indexed": len(chunks),
                "manifest": manifest,
            }

    def search(
        self,
        query: str,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        method: str = "hybrid_rrf",
        use_reranker: bool = True,
    ) -> dict[str, Any]:
        """Execute hybrid retrieval + optional cross-encoder reranking with timing."""
        if not self.is_indexed:
            return {
                "query": query,
                "indexed": False,
                "retrieval_method": method,
                "retrieval_latency_ms": 0.0,
                "rerank_latency_ms": 0.0,
                "candidate_count": 0,
                "results": [],
                "citations": [],
            }

        k_retrieve = top_k or self.settings.retrieval_top_k
        k_rerank = rerank_top_k or self.settings.rerank_top_k

        t0 = time.perf_counter()
        candidates: list[RetrievedCandidate] = self.hybrid_retriever.search(
            query=query,
            top_k=k_retrieve,
            method=method,
        )
        retrieval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rerank_latency_ms = 0.0
        if use_reranker and candidates:
            t1 = time.perf_counter()
            final_results = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=k_rerank,
            )
            rerank_latency_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        else:
            final_results = candidates[:k_rerank]

        citations = [
            {
                "source_filename": c.chunk.source_filename,
                "page_number": c.chunk.page_number,
                "subject": c.chunk.subject,
                "topic": c.chunk.topic,
                "score": round(
                    c.rerank_score if c.rerank_score is not None else c.score, 4
                ),
            }
            for c in final_results
        ]

        return {
            "query": query,
            "indexed": True,
            "retrieval_method": method,
            "retrieval_latency_ms": retrieval_latency_ms,
            "rerank_latency_ms": rerank_latency_ms,
            "candidate_count": len(candidates),
            "results": [c.to_dict() for c in final_results],
            "citations": citations,
        }


_rag_service_instance: RAGService | None = None
_rag_service_lock = threading.Lock()


def get_rag_service() -> RAGService:
    """Return process-wide singleton RAGService."""
    global _rag_service_instance
    if _rag_service_instance is None:
        with _rag_service_lock:
            if _rag_service_instance is None:
                _rag_service_instance = RAGService()
    return _rag_service_instance

