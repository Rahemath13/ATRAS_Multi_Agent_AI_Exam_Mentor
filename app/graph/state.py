"""Shared typed state definition for the ATRAS LangGraph workflow."""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class ATRASState(TypedDict, total=False):
    """Shared state passed across all LangGraph agent nodes."""

    # Persistent conversation history managed by LangGraph checkpointer
    messages: Annotated[list[BaseMessage], add_messages]

    # Request identity
    student_id: str
    session_id: str
    user_query: str

    # Optional structured inputs attached by API endpoints
    scores: dict[str, float] | None
    daily_hours: float | None
    exam_date: str | None

    # Router outputs
    intent: str
    route_confidence: float
    route_reasoning: str
    needs_study_plan: bool

    # Specialised agent outputs
    rag_result: dict[str, Any] | None
    performance_result: dict[str, Any] | None
    study_plan_result: dict[str, Any] | None
    general_answer: str | None
    citations: list[dict[str, Any]]
    retrieved_passages: list[dict[str, Any]]

    # Observability & final output
    agent_trace: list[str]
    final_response: str
    error: str | None

