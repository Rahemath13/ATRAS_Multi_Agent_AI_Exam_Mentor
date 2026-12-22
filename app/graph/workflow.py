"""Compiled LangGraph StateGraph orchestrating ATRAS specialised agents."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from app.graph.nodes import make_nodes
from app.graph.state import ATRASState
from app.llm import get_shared_llm, is_llm_configured
from app.memory.checkpointer import create_sqlite_checkpointer, serialize_messages
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)


def _route_from_router(state: ATRASState) -> str:
    intent = state.get("intent", "RAG_QUERY")
    mapping = {
        "RAG_QUERY": "rag_agent",
        "PERFORMANCE_ANALYSIS": "performance_agent",
        "STUDY_PLAN": "study_planner_agent",
        "GENERAL_QUERY": "general_handler",
    }
    return mapping.get(intent, "rag_agent")


def _route_after_performance(state: ATRASState) -> str:
    if state.get("needs_study_plan"):
        return "study_planner_agent"
    return "response_agent"


def build_atras_graph(
    checkpointer=None,
    llm=None,
    rag_service: RAGService | None = None,
    log_mlflow: bool = True,
):
    """Build and compile the ATRAS multi-agent LangGraph workflow."""
    nodes = make_nodes(llm=llm, rag_service=rag_service, log_mlflow=log_mlflow)

    builder = StateGraph(ATRASState)
    for name, func in nodes.items():
        builder.add_node(name, func)

    builder.add_edge(START, "router_agent")
    builder.add_conditional_edges(
        "router_agent",
        _route_from_router,
        {
            "rag_agent": "rag_agent",
            "performance_agent": "performance_agent",
            "study_planner_agent": "study_planner_agent",
            "general_handler": "general_handler",
        },
    )
    builder.add_edge("rag_agent", "response_agent")
    builder.add_conditional_edges(
        "performance_agent",
        _route_after_performance,
        {
            "study_planner_agent": "study_planner_agent",
            "response_agent": "response_agent",
        },
    )
    builder.add_edge("study_planner_agent", "response_agent")
    builder.add_edge("general_handler", "response_agent")
    builder.add_edge("response_agent", END)

    return builder.compile(checkpointer=checkpointer)


class ATRASWorkflowManager:
    """Manages compiled LangGraph lifecycle and persistent SQLite checkpointer."""

    def __init__(self, llm=None, rag_service: RAGService | None = None) -> None:
        self._checkpointer, self._conn = create_sqlite_checkpointer()
        resolved_llm = llm
        if resolved_llm is None and is_llm_configured():
            try:
                resolved_llm = get_shared_llm()
            except Exception as exc:
                logger.warning("Failed to initialize Groq LLM: %s", exc)
        self.graph = build_atras_graph(
            checkpointer=self._checkpointer,
            llm=resolved_llm,
            rag_service=rag_service,
        )

    def invoke_chat(
        self,
        student_id: str,
        session_id: str,
        message: str,
        scores: dict[str, float] | None = None,
        daily_hours: float | None = None,
        exam_date: str | None = None,
    ) -> dict[str, Any]:
        """Run one conversation turn under a persistent session thread_id."""
        config = {"configurable": {"thread_id": session_id}}
        initial_input: ATRASState = {
            "messages": [HumanMessage(content=message)],
            "student_id": student_id,
            "session_id": session_id,
            "user_query": message,
            "scores": scores,
            "daily_hours": daily_hours,
            "exam_date": exam_date,
            "agent_trace": [],
        }
        return self.graph.invoke(initial_input, config=config)

    def get_session_history(self, session_id: str) -> dict[str, Any]:
        """Load persisted conversation state for a given session_id."""
        config = {"configurable": {"thread_id": session_id}}
        snapshot = self.graph.get_state(config)
        values = snapshot.values or {}
        messages = values.get("messages", [])
        return {
            "session_id": session_id,
            "student_id": values.get("student_id"),
            "last_intent": values.get("intent"),
            "messages": serialize_messages(messages),
            "message_count": len(messages),
        }

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

