"""Standalone FastMCP STDIO server exposing ATRAS capabilities as validated MCP tools."""

from __future__ import annotations

import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any

# Ensure repository root is importable when launched as a subprocess
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastmcp import FastMCP

from app.config import get_settings
from app.database.session import get_session_factory, init_db
from app.logging_config import configure_logging
from app.services.performance_service import (
    analyze_performance,
    get_student_performance_snapshot,
)
from app.services.rag_service import get_rag_service
from app.services.study_plan_service import (
    generate_study_plan as build_study_plan,
)

# CRITICAL: Log to stderr ONLY so stdout remains clean for STDIO JSON-RPC transport.
settings = get_settings()
configure_logging(level=settings.log_level, use_stderr=True)
logger = logging.getLogger("atras.mcp_server")

init_db()
mcp = FastMCP(name="ATRAS-Exam-Mentor-MCP")


@mcp.tool()
def search_syllabus(
    query: str,
    top_k: int = 4,
    method: str = "hybrid_rrf",
) -> dict[str, Any]:
    """Search official syllabus PDFs using hybrid retrieval (FAISS + BM25 + RRF) and reranking.

    Args:
        query: Natural-language syllabus question or topic keywords.
        top_k: Number of final reranked passages to return (1-10).
        method: Retrieval strategy: 'hybrid_rrf', 'semantic', or 'bm25'.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return {"error": "query must not be empty.", "results": [], "citations": []}
    if method not in {"hybrid_rrf", "semantic", "bm25"}:
        return {
            "error": "method must be one of 'hybrid_rrf', 'semantic', or 'bm25'.",
            "results": [],
            "citations": [],
        }
    bounded_k = max(1, min(int(top_k), 10))
    try:
        rag_service = get_rag_service()
        return rag_service.search(
            query=clean_query,
            rerank_top_k=bounded_k,
            method=method,
            use_reranker=get_settings().use_reranker,
        )
    except Exception as exc:
        logger.exception("MCP search_syllabus failed: %s", exc)
        return {"error": f"Syllabus search failed: {exc}", "results": [], "citations": []}


@mcp.tool()
def get_student_performance(student_id: str) -> dict[str, Any]:
    """Retrieve the latest stored examination scores and performance analysis for a student.

    Args:
        student_id: Unique identifier of the student (e.g., 'student_001').
    """
    clean_id = (student_id or "").strip()
    if not clean_id:
        return {"error": "student_id must not be empty.", "found": False}
    db = get_session_factory()()
    try:
        return get_student_performance_snapshot(db=db, student_id=clean_id)
    except Exception as exc:
        logger.exception("MCP get_student_performance failed: %s", exc)
        return {"error": f"Failed to retrieve performance: {exc}", "found": False}
    finally:
        db.close()


@mcp.tool()
def analyze_student_performance(
    student_id: str,
    scores: dict[str, float],
    max_score: float = 100.0,
    topic_scores: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Deterministically analyze student subject marks, classify bands, and persist results.

    Args:
        student_id: Unique identifier of the student.
        scores: Mapping of subject name to numeric score (e.g., {'Python': 85, 'Statistics': 45}).
        max_score: Maximum achievable score per subject (default 100.0).
        topic_scores: Optional nested mapping of subject -> {topic: score}.
    """
    db = get_session_factory()()
    try:
        return analyze_performance(
            student_id=student_id,
            scores=scores,
            max_score=max_score,
            topic_scores=topic_scores,
            db=db,
        )
    except ValueError as exc:
        return {"error": str(exc)}
    except Exception as exc:
        logger.exception("MCP analyze_student_performance failed: %s", exc)
        return {"error": f"Performance analysis failed: {exc}"}
    finally:
        db.close()


@mcp.tool()
def generate_study_plan(
    student_id: str,
    exam_date: str,
    daily_hours: float,
    weak_subjects: list[str] | None = None,
    all_subjects: list[str] | None = None,
    priority_topics: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Generate and validate a personalized daily study schedule and persist it to SQLite.

    Args:
        student_id: Unique identifier of the student.
        exam_date: Target examination date in ISO format (YYYY-MM-DD).
        daily_hours: Maximum available study hours per day (0 < hours <= 16).
        weak_subjects: Optional list of weak subjects to prioritize.
        all_subjects: Optional complete list of exam subjects.
        priority_topics: Optional mapping of subject -> priority topic names.
    """
    try:
        parsed_exam_date = date.fromisoformat(exam_date.strip())
    except Exception:
        return {"error": "exam_date must be a valid ISO date string (YYYY-MM-DD)."}

    db = get_session_factory()()
    try:
        return build_study_plan(
            student_id=student_id,
            exam_date=parsed_exam_date,
            daily_hours=float(daily_hours),
            weak_subjects=weak_subjects,
            all_subjects=all_subjects,
            priority_topics=priority_topics,
            db=db,
        )
    except ValueError as exc:
        return {"error": str(exc)}
    except Exception as exc:
        logger.exception("MCP generate_study_plan failed: %s", exc)
        return {"error": f"Study plan generation failed: {exc}"}
    finally:
        db.close()


if __name__ == "__main__":
    logger.info("Starting ATRAS FastMCP STDIO server...")
    mcp.run(transport="stdio")

