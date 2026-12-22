"""API integration tests using FastAPI TestClient."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.database.session import get_db, get_engine, get_session_factory, init_db
from app.main import create_app
from app.services import rag_service as rag_module


@pytest.fixture()
def api_client(tmp_path, monkeypatch, fake_rag_service, fake_llm):
    db_path = tmp_path / "api_test.db"
    ckpt_path = tmp_path / "api_ckpt.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(ckpt_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data" / "syllabus"))
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path / "artifacts" / "faiss_index"))
    monkeypatch.setenv("ENABLE_MCP", "false")
    monkeypatch.setenv("MLFLOW_ENABLED", "false")
    monkeypatch.setenv("GROQ_API_KEY", "")

    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()

    monkeypatch.setattr(rag_module, "_rag_service_instance", fake_rag_service)
    monkeypatch.setattr("app.api.routes.get_rag_service", lambda: fake_rag_service)
    monkeypatch.setattr("app.main.get_rag_service", lambda: fake_rag_service)

    from app.graph import workflow as workflow_module

    orig_init = workflow_module.ATRASWorkflowManager.__init__

    def _patched_init(self, llm=None, rag_service=None):
        orig_init(self, llm=fake_llm, rag_service=fake_rag_service)

    monkeypatch.setattr(workflow_module.ATRASWorkflowManager, "__init__", _patched_init)

    init_db()
    app = create_app()

    def _override_db():
        s = get_session_factory()()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = _override_db

    with TestClient(app) as client:
        yield client

    get_engine().dispose()
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["rag_indexed"] is True


def test_upload_syllabus_and_validation(api_client: TestClient, sample_pdf_bytes: bytes) -> None:
    bad = api_client.post(
        "/upload-syllabus",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400

    good = api_client.post(
        "/upload-syllabus",
        files={"file": ("ml_official.pdf", sample_pdf_bytes, "application/pdf")},
        data={"subject": "Machine Learning"},
    )
    assert good.status_code == 201
    payload = good.json()
    assert payload["stored_filename"] == "ml_official.pdf"
    assert payload["page_count"] == 2

    listing = api_client.get("/syllabus")
    assert listing.status_code == 200
    assert listing.json()["documents"]


def test_performance_and_study_plan_endpoints(api_client: TestClient) -> None:
    perf = api_client.post(
        "/performance/analyze",
        json={
            "student_id": "student_001",
            "scores": {
                "Python": 85,
                "Statistics": 45,
                "Machine Learning": 60,
                "Deep Learning": 40,
            },
        },
    )
    assert perf.status_code == 200
    assert perf.json()["weak_subjects"] == ["Statistics", "Deep Learning"]

    exam_date = (date.today() + timedelta(days=4)).isoformat()
    plan = api_client.post(
        "/study-plan/generate",
        json={
            "student_id": "student_001",
            "exam_date": exam_date,
            "daily_hours": 3.0,
        },
    )
    assert plan.status_code == 200
    assert plan.json()["validation_passed"] is True
    assert plan.json()["weak_subjects"] == ["Statistics", "Deep Learning"]


def test_chat_session_memory_and_ownership_isolation(api_client: TestClient) -> None:
    turn1 = api_client.post(
        "/chat",
        json={
            "student_id": "student_001",
            "session_id": "sess_demo_1",
            "message": "Explain supervised learning.",
        },
    )
    assert turn1.status_code == 200
    data1 = turn1.json()
    assert data1["intent"] == "RAG_QUERY"
    assert data1["citations"]

    # Cross-student hijack must be rejected with 403
    hijack = api_client.post(
        "/chat",
        json={
            "student_id": "student_002",
            "session_id": "sess_demo_1",
            "message": "Show me their chat",
        },
    )
    assert hijack.status_code == 403

    hist = api_client.get("/sessions/sess_demo_1", params={"student_id": "student_001"})
    assert hist.status_code == 200
    assert hist.json()["message_count"] == 2

    hist_forbidden = api_client.get("/sessions/sess_demo_1", params={"student_id": "student_002"})
    assert hist_forbidden.status_code == 403

