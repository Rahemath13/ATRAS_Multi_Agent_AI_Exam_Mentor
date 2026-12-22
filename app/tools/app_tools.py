"""Reusable LangChain tools backed by ATRAS services and optional MCP invocation."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from langchain_core.tools import tool

from app.config import get_settings
from app.database.repository import get_session_metadata
from app.database.session import get_session_factory
from app.services.performance_service import (
    analyze_performance,
    get_student_performance_snapshot,
)
from app.services.rag_service import get_rag_service
from app.services.study_plan_service import (
    generate_study_plan as build_study_plan,
)
from app.tools.mcp_client import invoke_mcp_tool

logger = logging.getLogger(__name__)


def _maybe_call_mcp(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
    """Invoke MCP tool when enabled, returning None on transport error for safe fallback."""
    cfg = get_settings()
    if not cfg.enable_mcp:
        return None
    try:
        response = invoke_mcp_tool(tool_name=tool_name, arguments=arguments)
        if not response.get("is_error") and isinstance(response.get("payload"), dict):
            return response["payload"]
    except Exception as exc:
        logger.warning("MCP invocation '%s' unavailable, using direct service: %s", tool_name, exc)
    return None


@tool
def syllabus_search_tool(query: str, top_k: int = 4) -> dict[str, Any]:
    """Search official syllabus PDFs using hybrid semantic + BM25 search and reranking."""
    mcp_result = _maybe_call_mcp("search_syllabus", {"query": query, "top_k": top_k})
    if mcp_result is not None:
        mcp_result["via_mcp"] = True
        return mcp_result

    direct = get_rag_service().search(
        query=query,
        rerank_top_k=top_k,
        use_reranker=get_settings().use_reranker,
    )
    direct["via_mcp"] = False
    return direct


@tool
def student_performance_lookup_tool(student_id: str) -> dict[str, Any]:
    """Retrieve the latest stored exam scores and analysis for a student."""
    mcp_result = _maybe_call_mcp("get_student_performance", {"student_id": student_id})
    if mcp_result is not None:
        mcp_result["via_mcp"] = True
        return mcp_result

    db = get_session_factory()()
    try:
        result = get_student_performance_snapshot(db=db, student_id=student_id)
        result["via_mcp"] = False
        return result
    finally:
        db.close()


@tool
def performance_analysis_tool(
    student_id: str,
    scores: dict[str, float],
    max_score: float = 100.0,
) -> dict[str, Any]:
    """Deterministically analyze student subject marks and save results to SQLite."""
    mcp_result = _maybe_call_mcp(
        "analyze_student_performance",
        {"student_id": student_id, "scores": scores, "max_score": max_score},
    )
    if mcp_result is not None and "error" not in mcp_result:
        mcp_result["via_mcp"] = True
        return mcp_result

    db = get_session_factory()()
    try:
        result = analyze_performance(
            student_id=student_id,
            scores=scores,
            max_score=max_score,
            db=db,
        )
        result["via_mcp"] = False
        return result
    finally:
        db.close()


@tool
def study_plan_generation_tool(
    student_id: str,
    exam_date: str,
    daily_hours: float,
    weak_subjects: list[str] | None = None,
    all_subjects: list[str] | None = None,
    priority_topics: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Generate and validate a daily exam study schedule saved to SQLite."""
    mcp_result = _maybe_call_mcp(
        "generate_study_plan",
        {
            "student_id": student_id,
            "exam_date": exam_date,
            "daily_hours": daily_hours,
            "weak_subjects": weak_subjects,
            "all_subjects": all_subjects,
            "priority_topics": priority_topics,
        },
    )
    if mcp_result is not None and "error" not in mcp_result:
        mcp_result["via_mcp"] = True
        return mcp_result

    db = get_session_factory()()
    try:
        result = build_study_plan(
            student_id=student_id,
            exam_date=date.fromisoformat(exam_date),
            daily_hours=daily_hours,
            weak_subjects=weak_subjects,
            all_subjects=all_subjects,
            priority_topics=priority_topics,
            db=db,
        )
        result["via_mcp"] = False
        return result
    finally:
        db.close()


@tool
def session_info_tool(session_id: str, student_id: str) -> dict[str, Any]:
    """Retrieve metadata for a student's conversation session."""
    db = get_session_factory()()
    try:
        meta = get_session_metadata(db=db, session_id=session_id, student_id=student_id)
        if meta is None:
            return {"found": False, "session_id": session_id, "student_id": student_id}
        return {
            "found": True,
            "session_id": meta.session_id,
            "student_id": meta.student_id,
            "title": meta.title,
            "message_count": meta.message_count,
            "last_intent": meta.last_intent,
            "created_at": meta.created_at.isoformat() if meta.created_at else None,
            "updated_at": meta.updated_at.isoformat() if meta.updated_at else None,
        }
    finally:
        db.close()


ALL_AGENT_TOOLS = [
    syllabus_search_tool,
    student_performance_lookup_tool,
    performance_analysis_tool,
    study_plan_generation_tool,
    session_info_tool,
]

