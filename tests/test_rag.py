"""Tests for PDF ingestion, chunking, embeddings, FAISS, BM25, RRF, reranking, and RAG grounding."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agents.rag_agent import run_rag_agent
from app.rag.chunking import chunk_pages
from app.rag.pdf_loader import (
    PDFValidationError,
    load_pdf,
    sanitize_filename,
    validate_pdf_bytes,
)
from app.rag.vector_store import FAISSVectorStore
from tests.conftest import FakeEmbeddingProvider


def test_pdf_loading_and_metadata(sample_pdf_path: Path) -> None:
    pages, summary = load_pdf(sample_pdf_path, subject="Machine Learning")
    assert summary["page_count"] == 2
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert pages[0].subject == "Machine Learning"
    assert "Supervised learning" in pages[0].text


def test_pdf_validation_rejects_invalid_files() -> None:
    assert sanitize_filename("../../evil file name!!.pdf") == "evil_file_name.pdf"

    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"%PDF-1.4...", "notes.txt", max_size_bytes=1024)

    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"NOT_A_PDF", "notes.pdf", max_size_bytes=1024)

    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"%PDF-" + b"a" * 2048, "big.pdf", max_size_bytes=1024)


def test_chunking_preserves_pages_and_topics(sample_pdf_path: Path) -> None:
    pages, _ = load_pdf(sample_pdf_path, subject="Machine Learning")
    chunks = chunk_pages(pages, chunk_size=260, chunk_overlap=40)
    assert len(chunks) >= 2
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(c.source_filename == "sample_ml_syllabus.pdf" for c in chunks)
    assert any(c.topic and "Unit 1" in c.topic for c in chunks)


def test_embeddings_and_faiss_save_load(tmp_path: Path, sample_pdf_path: Path) -> None:
    pages, _ = load_pdf(sample_pdf_path, subject="Machine Learning")
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)
    embedder = FakeEmbeddingProvider(dim=64)

    index_dir = tmp_path / "faiss_store"
    store = FAISSVectorStore(index_dir=index_dir, embedding_provider=embedder)
    manifest = store.build(chunks, save=True)
    assert manifest["chunk_count"] == len(chunks)
    assert store.is_ready

    reloaded = FAISSVectorStore(index_dir=index_dir, embedding_provider=embedder)
    assert reloaded.load() is True
    results = reloaded.search("supervised learning regression", top_k=2)
    assert len(results) >= 1
    assert results[0][0].page_number == 1


def test_bm25_and_hybrid_rrf_and_reranking(fake_rag_service) -> None:
    bm25_res = fake_rag_service.search(
        query="backpropagation neural networks",
        method="bm25",
        use_reranker=False,
    )
    assert bm25_res["results"]
    assert bm25_res["results"][0]["page_number"] == 2

    hybrid_res = fake_rag_service.search(
        query="supervised learning overfitting",
        method="hybrid_rrf",
        use_reranker=True,
    )
    assert hybrid_res["results"]
    assert hybrid_res["citations"]
    top = hybrid_res["results"][0]
    assert top["page_number"] == 1
    assert top["source_filename"] == "sample_ml_syllabus.pdf"
    assert top["rerank_score"] is not None


def test_rag_agent_citations_and_unsupported_question(fake_rag_service, fake_llm) -> None:
    supported = run_rag_agent(
        query="Explain supervised learning from the syllabus.",
        llm=fake_llm,
        rag_service=fake_rag_service,
        log_mlflow=False,
    )
    assert supported["grounded"] is True
    assert supported["citations"]
    assert "sample_ml_syllabus.pdf" in supported["answer"]

    unsupported = run_rag_agent(
        query="How do I bake a chocolate souffle?",
        llm=fake_llm,
        rag_service=fake_rag_service,
        log_mlflow=False,
    )
    assert unsupported["insufficient_context"] is True
    assert unsupported["grounded"] is False
    assert "could not find sufficient information" in unsupported["answer"].lower()

