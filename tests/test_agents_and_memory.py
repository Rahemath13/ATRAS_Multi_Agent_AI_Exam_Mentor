"""Tests for agent routing, combined workflows, and persistent SQLite session memory."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import HumanMessage

from app.agents.router_agent import route_request
from app.graph.workflow import build_atras_graph
from app.memory.checkpointer import create_sqlite_checkpointer


def test_router_classifies_all_intents(fake_llm) -> None:
    assert route_request("What is supervised learning?", llm=fake_llm).intent == "RAG_QUERY"
    assert (
        route_request("Analyze my marks Python: 85, Statistics: 45", llm=fake_llm).intent
        == "PERFORMANCE_ANALYSIS"
    )
    assert route_request("Build me a study plan for 3 hours a day", llm=fake_llm).intent == "STUDY_PLAN"
    assert route_request("hello", llm=fake_llm).intent == "GENERAL_QUERY"

    combined = route_request(
        "Analyze my marks Python: 85, Statistics: 45 and create a study plan for 3 hours a day",
        llm=fake_llm,
    )
    assert combined.intent == "PERFORMANCE_ANALYSIS"
    assert combined.needs_study_plan is True


def test_combined_performance_to_study_plan_workflow(
    tmp_path: Path, monkeypatch, fake_rag_service, fake_llm
) -> None:
    from app.config import get_settings
    from app.database.session import get_engine, get_session_factory, init_db

    db_path = tmp_path / "combined_app.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    init_db()

    saver, conn = create_sqlite_checkpointer(tmp_path / "ckpt.db")
    try:
        graph = build_atras_graph(
            checkpointer=saver,
            llm=fake_llm,
            rag_service=fake_rag_service,
            log_mlflow=False,
        )
        out = graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            "Analyze my marks Python: 85, Statistics: 45, "
                            "Machine Learning: 60, Deep Learning: 40 and create a study plan "
                            "for 3 hours a day in 5 days"
                        )
                    )
                ],
                "student_id": "student_001",
                "session_id": "sess_combined",
                "agent_trace": [],
            },
            config={"configurable": {"thread_id": "sess_combined"}},
        )
        assert out["agent_trace"] == [
            "router_agent",
            "performance_agent",
            "study_planner_agent",
            "response_agent",
        ]
        assert out["performance_result"]["weak_subjects"] == ["Statistics", "Deep Learning"]
        assert out["study_plan_result"]["validation_passed"] is True
        assert out["study_plan_result"]["daily_hours"] == 3.0
    finally:
        conn.close()
        get_engine().dispose()
        get_settings.cache_clear()
        get_engine.cache_clear()
        get_session_factory.cache_clear()


def test_sqlite_session_memory_persists_across_restart_and_isolates_sessions(
    tmp_path: Path, fake_rag_service, fake_llm
) -> None:
    ckpt_path = tmp_path / "persistent_ckpt.db"

    # First lifecycle
    saver1, conn1 = create_sqlite_checkpointer(ckpt_path)
    graph1 = build_atras_graph(
        checkpointer=saver1,
        llm=fake_llm,
        rag_service=fake_rag_service,
        log_mlflow=False,
    )
    graph1.invoke(
        {
            "messages": [HumanMessage(content="Explain supervised learning.")],
            "student_id": "student_A",
            "session_id": "sess_A",
            "agent_trace": [],
        },
        config={"configurable": {"thread_id": "sess_A"}},
    )
    conn1.close()

    # Simulated restart: brand new connection & compiled graph
    saver2, conn2 = create_sqlite_checkpointer(ckpt_path)
    try:
        graph2 = build_atras_graph(
            checkpointer=saver2,
            llm=fake_llm,
            rag_service=fake_rag_service,
            log_mlflow=False,
        )
        follow_up = graph2.invoke(
            {
                "messages": [HumanMessage(content="Give me an example of it.")],
                "student_id": "student_A",
                "session_id": "sess_A",
                "agent_trace": [],
            },
            config={"configurable": {"thread_id": "sess_A"}},
        )
        assert follow_up["rag_result"]["search_query"] != "Give me an example of it."
        assert "supervised learning" in follow_up["rag_result"]["search_query"].lower()
        assert len(follow_up["messages"]) == 4

        # Session isolation check
        other = graph2.get_state({"configurable": {"thread_id": "sess_B"}})
        assert not (other.values or {}).get("messages")
    finally:
        conn2.close()

