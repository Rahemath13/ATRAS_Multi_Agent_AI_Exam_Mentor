"""Shared pytest fixtures for fast, deterministic, external-API-free testing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from langchain_core.messages import AIMessage

from app.agents.router_agent import RouteDecision
from app.config import Settings
from app.database.session import create_isolated_session_factory
from app.rag.hybrid_search import RetrievedCandidate, tokenize
from app.services.rag_service import RAGService


class FakeEmbeddingProvider:
    """Deterministic bag-of-words hashed embedding provider (no downloads needed)."""

    def __init__(self, dim: int = 64) -> None:
        self.model_name = "fake-hash-embedder"
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


_STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "in", "for", "do", "i", "how", "what", "and", "or"}


class FakeReranker:
    """Deterministic content-token overlap cross-encoder fake for tests."""

    def __init__(self) -> None:
        self.model_name = "fake-reranker"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedCandidate],
        top_k: int = 4,
    ) -> list[RetrievedCandidate]:
        q_tokens = set(tokenize(query)) - _STOPWORDS
        for cand in candidates:
            d_tokens = set(tokenize(cand.chunk.text)) - _STOPWORDS
            overlap = len(q_tokens & d_tokens)
            # Negative score when zero content-word overlap to test unsupported refusal
            cand.rerank_score = float(overlap) if overlap > 0 else -5.0
        ranked = sorted(
            candidates,
            key=lambda c: c.rerank_score if c.rerank_score is not None else -999.0,
            reverse=True,
        )
        return ranked[:top_k]


class FakeStructuredLLM:
    """Minimal mock mimicking ChatGroq.with_structured_output() and .invoke()."""

    def __init__(self, forced_intent: str | None = None, needs_study_plan: bool = False) -> None:
        self.forced_intent = forced_intent
        self.needs_study_plan = needs_study_plan
        self.calls: list[Any] = []

    def with_structured_output(self, _schema):
        parent = self

        class _StructuredRunner:
            def invoke(self, prompt: Any):
                parent.calls.append(("structured", prompt))
                if parent.forced_intent:
                    return RouteDecision(
                        intent=parent.forced_intent,
                        confidence=0.95,
                        needs_study_plan=parent.needs_study_plan,
                        reasoning="Mocked route decision.",
                    )
                raw = str(prompt)
                if "Student message:\n" in raw:
                    text = raw.split("Student message:\n", 1)[1].lower().strip()
                else:
                    text = raw.lower().strip()
                if ("marks" in text or "scores" in text) and "study plan" in text:
                    return RouteDecision(
                        intent="PERFORMANCE_ANALYSIS",
                        confidence=0.92,
                        needs_study_plan=True,
                        reasoning="Combined request.",
                    )
                if "marks" in text or "scores" in text:
                    return RouteDecision(
                        intent="PERFORMANCE_ANALYSIS",
                        confidence=0.9,
                        needs_study_plan=False,
                        reasoning="Marks provided.",
                    )
                if "study plan" in text or "schedule" in text:
                    return RouteDecision(
                        intent="STUDY_PLAN",
                        confidence=0.9,
                        needs_study_plan=False,
                        reasoning="Study plan requested.",
                    )
                if text in {"hello", "hi", "hey", "thanks"}:
                    return RouteDecision(
                        intent="GENERAL_QUERY",
                        confidence=0.95,
                        needs_study_plan=False,
                        reasoning="Greeting.",
                    )
                return RouteDecision(
                    intent="RAG_QUERY",
                    confidence=0.9,
                    needs_study_plan=False,
                    reasoning="Syllabus query.",
                )

        return _StructuredRunner()

    def invoke(self, messages: Any):
        self.calls.append(("invoke", messages))
        joined = str(messages)
        if "Rewrite the student's latest follow-up" in joined:
            return AIMessage(content="Give an example of supervised learning regression classification")
        if "<syllabus_context>" in joined:
            if "supervised learning" in joined.lower():
                return AIMessage(
                    content=(
                        "Supervised learning trains models on labeled input-output pairs, "
                        "including regression and classification [sample_ml_syllabus.pdf, p. 1]."
                    )
                )
            return AIMessage(
                content=(
                    "Based on the uploaded syllabus, backpropagation computes gradients "
                    "for neural network training [sample_ml_syllabus.pdf, p. 2]."
                )
            )
        return AIMessage(content="Hello! I am ATRAS, your AI exam mentor.")


def create_sample_pdf_bytes() -> bytes:
    """Create a small two-page syllabus PDF in memory via PyMuPDF."""
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        (
            "Unit 1: Machine Learning Fundamentals\n\n"
            "Supervised learning trains models using labeled datasets. "
            "Major tasks include linear regression, logistic regression, "
            "decision trees, and classification metrics such as precision, recall, and F1-score.\n\n"
            "Overfitting happens when a model memorizes noise. "
            "Regularization techniques include L1 Lasso, L2 Ridge, and cross-validation."
        ),
    )

    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        (
            "Unit 2: Deep Learning and Statistics\n\n"
            "Neural networks consist of input, hidden, and output layers trained "
            "using backpropagation and gradient descent.\n\n"
            "Statistics covers probability distributions, Bayes theorem, hypothesis testing, "
            "confidence intervals, and p-values for exam assessment."
        ),
    )

    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def sample_pdf_bytes() -> bytes:
    return create_sample_pdf_bytes()


@pytest.fixture()
def sample_pdf_path(tmp_path: Path, sample_pdf_bytes: bytes) -> Path:
    pdf_path = tmp_path / "sample_ml_syllabus.pdf"
    pdf_path.write_bytes(sample_pdf_bytes)
    return pdf_path


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        groq_api_key="",
        data_dir=tmp_path / "data" / "syllabus",
        artifacts_dir=tmp_path / "artifacts",
        faiss_index_dir=tmp_path / "artifacts" / "faiss_index",
        database_url=f"sqlite:///{(tmp_path / 'artifacts' / 'atras_test.db').as_posix()}",
        checkpoint_db_path=tmp_path / "artifacts" / "checkpoints_test.db",
        chunk_size=300,
        chunk_overlap=50,
        retrieval_top_k=6,
        rerank_top_k=3,
        min_rerank_score=0.0,
        enable_mcp=False,
        mlflow_enabled=False,
    )


@pytest.fixture()
def db_session(tmp_path: Path):
    db_path = tmp_path / "unit_test.db"
    engine, factory = create_isolated_session_factory(f"sqlite:///{db_path.as_posix()}")
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def fake_rag_service(test_settings: Settings, sample_pdf_bytes: bytes) -> RAGService:
    test_settings.ensure_directories()
    rag = RAGService(
        settings=test_settings,
        embedding_provider=FakeEmbeddingProvider(),
        reranker=FakeReranker(),
        auto_load=False,
    )
    rag.ingest_uploaded_pdf(
        filename="sample_ml_syllabus.pdf",
        content=sample_pdf_bytes,
        subject="Machine Learning",
    )
    return rag


@pytest.fixture()
def fake_llm() -> FakeStructuredLLM:
    return FakeStructuredLLM()
