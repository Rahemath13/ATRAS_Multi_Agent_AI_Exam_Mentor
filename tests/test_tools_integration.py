"""Tests verifying reusable LangChain tools and MCP routing inside agents."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from app.agents.performance_agent import run_performance_agent
from app.agents.rag_agent import run_rag_agent
from app.agents.study_planner_agent import run_study_planner_agent
from app.config import get_settings
from app.database.repository import touch_session_metadata
from app.database.session import get_engine, get_session_factory, init_db
from app.tools import app_tools
from app.tools.app_tools import (
    ALL_AGENT_TOOLS,
    performance_analysis_tool,
    session_info_tool,
    student_performance_lookup_tool,
    study_plan_generation_tool,
    syllabus_search_tool,
)


def _setup_isolated_db(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "tools_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("ENABLE_MCP", "false")
    monkeypatch.setenv("MLFLOW_ENABLED", "false")
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    init_db()


def _teardown_isolated_db():
    get_engine().dispose()
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()


def test_all_five_tools_registered() -> None:
    tool_names = {t.name for t in ALL_AGENT_TOOLS}
    assert tool_names == {
        "syllabus_search_tool",
        "student_performance_lookup_tool",
        "performance_analysis_tool",
        "study_plan_generation_tool",
        "session_info_tool",
    }


def test_agents_invoke_tools_with_direct_fallback(tmp_path: Path, monkeypatch, fake_rag_service) -> None:
    _setup_isolated_db(tmp_path, monkeypatch)
    try:
        # Patch singleton RAGService used inside syllabus_search_tool
        monkeypatch.setattr(app_tools, "get_rag_service", lambda: fake_rag_service)

        rag_out = run_rag_agent(
            query="Explain supervised learning.",
            llm=None,
            rag_service=None,
            log_mlflow=False,
        )
        assert rag_out["grounded"] is True
        assert rag_out["via_mcp"] is False

        perf_out = run_performance_agent(
            student_id="tool_student",
            user_message="Python: 85, Statistics: 45, Deep Learning: 40",
        )
        assert perf_out["weak_subjects"] == ["Statistics", "Deep Learning"]
        assert perf_out["via_mcp"] is False

        lookup_out = student_performance_lookup_tool.invoke({"student_id": "tool_student"})
        assert lookup_out["found"] is True
        assert lookup_out["via_mcp"] is False

        exam_str = (date.today() + timedelta(days=4)).isoformat()
        plan_out = run_study_planner_agent(
            student_id="tool_student",
            user_message=f"Create a study plan for 3 hours a day until {exam_str}",
            performance_result=perf_out,
        )
        assert plan_out["validation_passed"] is True
        assert plan_out["via_mcp"] is False

        # Session metadata tool check
        db = get_session_factory()()
        try:
            touch_session_metadata(
                db=db,
                session_id="tool_sess_1",
                student_id="tool_student",
                last_intent="RAG_QUERY",
                increment_messages=2,
                title="Supervised learning",
            )
        finally:
            db.close()

        sess_out = session_info_tool.invoke(
            {"session_id": "tool_sess_1", "student_id": "tool_student"}
        )
        assert sess_out["found"] is True
        assert sess_out["last_intent"] == "RAG_QUERY"
    finally:
        _teardown_isolated_db()


def test_tools_route_through_mcp_when_enabled(tmp_path: Path, monkeypatch) -> None:
    _setup_isolated_db(tmp_path, monkeypatch)
    monkeypatch.setenv("ENABLE_MCP", "true")
    get_settings.cache_clear()

    invoked: list[tuple[str, dict]] = []

    def _fake_invoke_mcp_tool(tool_name: str, arguments: dict, timeout_seconds=None):
        invoked.append((tool_name, arguments))
        if tool_name == "search_syllabus":
            return {
                "tool_name": tool_name,
                "is_error": False,
                "payload": {
                    "query": arguments["query"],
                    "indexed": True,
                    "retrieval_latency_ms": 10.0,
                    "rerank_latency_ms": 50.0,
                    "candidate_count": 1,
                    "results": [
                        {
                            "chunk_id": "c1",
                            "text": "Supervised learning trains on labeled data.",
                            "source_filename": "mock.pdf",
                            "page_number": 1,
                            "subject": "ML",
                            "topic": "Unit 1",
                            "score": 1.0,
                            "rerank_score": 5.0,
                        }
                    ],
                    "citations": [{"source_filename": "mock.pdf", "page_number": 1}],
                },
            }
        if tool_name == "analyze_student_performance":
            return {
                "tool_name": tool_name,
                "is_error": False,
                "payload": {"student_id": arguments["student_id"], "weak_subjects": ["Stats"]},
            }
        if tool_name == "generate_study_plan":
            return {
                "tool_name": tool_name,
                "is_error": False,
                "payload": {"student_id": arguments["student_id"], "validation_passed": True},
            }
        return {"tool_name": tool_name, "is_error": False, "payload": {"found": True}}

    monkeypatch.setattr(app_tools, "invoke_mcp_tool", _fake_invoke_mcp_tool)
    try:
        s_out = syllabus_search_tool.invoke({"query": "supervised learning", "top_k": 2})
        p_out = performance_analysis_tool.invoke(
            {"student_id": "s1", "scores": {"Python": 85, "Stats": 40}}
        )
        pl_out = study_plan_generation_tool.invoke(
            {
                "student_id": "s1",
                "exam_date": (date.today() + timedelta(days=3)).isoformat(),
                "daily_hours": 2.0,
            }
        )
        l_out = student_performance_lookup_tool.invoke({"student_id": "s1"})

        assert s_out["via_mcp"] is True
        assert p_out["via_mcp"] is True
        assert pl_out["via_mcp"] is True
        assert l_out["via_mcp"] is True
        assert [name for name, _ in invoked] == [
            "search_syllabus",
            "analyze_student_performance",
            "generate_study_plan",
            "get_student_performance",
        ]
    finally:
        _teardown_isolated_db()

