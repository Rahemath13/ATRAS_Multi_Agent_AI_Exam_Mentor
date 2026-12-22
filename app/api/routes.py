"""FastAPI REST endpoints delegating business logic to services and LangGraph."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    HealthResponse,
    PerformanceAnalyzeRequest,
    SessionHistoryResponse,
    StudyPlanGenerateRequest,
    UploadSyllabusResponse,
)
from app.config import get_settings
from app.database.repository import (
    SessionOwnershipError,
    ensure_session_ownership,
    get_session_metadata,
    list_syllabus_documents,
    touch_session_metadata,
)
from app.database.session import get_db
from app.llm import is_llm_configured
from app.rag.pdf_loader import PDFValidationError
from app.services.performance_service import analyze_performance
from app.services.rag_service import get_rag_service
from app.services.study_plan_service import generate_study_plan
from app.tools.mcp_client import discover_mcp_tools

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and component readiness status."""
    settings = get_settings()
    rag = get_rag_service()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        rag_indexed=rag.is_indexed,
        indexed_chunks=rag.chunk_count,
        llm_configured=is_llm_configured(settings),
        mcp_enabled=settings.enable_mcp,
        mlflow_enabled=settings.mlflow_enabled,
    )


@router.post("/chat", response_model=ChatResponse, tags=["AI Mentor"])
def chat_endpoint(
    payload: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Execute the multi-agent LangGraph workflow with persistent session memory."""
    session_id = (payload.session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
    student_id = payload.student_id.strip()

    try:
        ensure_session_ownership(
            db=db,
            session_id=session_id,
            student_id=student_id,
            title=payload.message[:120],
        )
    except SessionOwnershipError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    workflow = request.app.state.workflow_manager
    t0 = time.perf_counter()
    try:
        state = workflow.invoke_chat(
            student_id=student_id,
            session_id=session_id,
            message=payload.message.strip(),
            scores=payload.scores,
            daily_hours=payload.daily_hours,
            exam_date=payload.exam_date.isoformat() if payload.exam_date else None,
        )
    except Exception as exc:
        logger.exception("Chat workflow execution failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process chat request safely. Check server logs for details.",
        ) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    intent = state.get("intent", "GENERAL_QUERY")
    touch_session_metadata(
        db=db,
        session_id=session_id,
        student_id=student_id,
        last_intent=intent,
        increment_messages=2,
        title=payload.message[:120],
    )

    citations = [
        Citation(**c) if isinstance(c, dict) else c for c in state.get("citations", [])
    ]
    return ChatResponse(
        student_id=student_id,
        session_id=session_id,
        intent=intent,
        route_reasoning=state.get("route_reasoning", ""),
        answer=state.get("final_response", ""),
        citations=citations,
        retrieved_passages=state.get("retrieved_passages", []),
        performance_result=state.get("performance_result"),
        study_plan_result=state.get("study_plan_result"),
        agent_trace=state.get("agent_trace", []),
        latency_ms=elapsed_ms,
    )


@router.post(
    "/upload-syllabus",
    response_model=UploadSyllabusResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Syllabus RAG"],
)
async def upload_syllabus_endpoint(
    file: UploadFile = File(...),
    subject: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> UploadSyllabusResponse:
    """Validate, ingest, and rebuild FAISS + BM25 indexes with a syllabus PDF."""
    settings = get_settings()
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are supported.",
        )

    content = await file.read(settings.max_upload_size_bytes + 1)
    rag = get_rag_service()
    try:
        summary = rag.ingest_uploaded_pdf(
            filename=filename,
            content=content,
            subject=subject,
            db=db,
        )
    except PDFValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Syllabus upload failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to ingest syllabus PDF.",
        ) from exc

    return UploadSyllabusResponse(**summary)


@router.get("/syllabus", tags=["Syllabus RAG"])
def list_syllabus_endpoint(db: Session = Depends(get_db)) -> dict[str, Any]:
    """List ingested syllabus documents and index metadata."""
    docs = list_syllabus_documents(db)
    rag = get_rag_service()
    return {
        "indexed": rag.is_indexed,
        "total_chunks": rag.chunk_count,
        "documents": [
            {
                "id": d.id,
                "original_filename": d.original_filename,
                "stored_filename": d.stored_filename,
                "subject": d.subject,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
                "file_size_bytes": d.file_size_bytes,
                "ingested_at": d.ingested_at.isoformat() if d.ingested_at else None,
            }
            for d in docs
        ],
    }


@router.post("/performance/analyze", tags=["Performance Analysis"])
def analyze_performance_endpoint(
    payload: PerformanceAnalyzeRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run deterministic subject-wise performance analysis and store results."""
    try:
        return analyze_performance(
            student_id=payload.student_id,
            scores=payload.scores,
            max_score=payload.max_score,
            topic_scores=payload.topic_scores,
            db=db,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Performance analysis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to analyze student performance.",
        ) from exc


@router.post("/study-plan/generate", tags=["Study Planner"])
def generate_study_plan_endpoint(
    payload: StudyPlanGenerateRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Generate, deterministically validate, and persist a personalized study plan."""
    try:
        return generate_study_plan(
            student_id=payload.student_id,
            exam_date=payload.exam_date,
            daily_hours=payload.daily_hours,
            weak_subjects=payload.weak_subjects,
            all_subjects=payload.all_subjects,
            priority_topics=payload.priority_topics,
            completed_topics=payload.completed_topics,
            db=db,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Study plan generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate study plan.",
        ) from exc


@router.get("/sessions/{session_id}", response_model=SessionHistoryResponse, tags=["Sessions"])
def get_session_endpoint(
    session_id: str,
    request: Request,
    student_id: str | None = Query(default=None, max_length=64),
    db: Session = Depends(get_db),
) -> SessionHistoryResponse:
    """Retrieve persisted conversation history and metadata for a session ID."""
    try:
        meta = get_session_metadata(db=db, session_id=session_id, student_id=student_id)
    except SessionOwnershipError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    workflow = request.app.state.workflow_manager
    history = workflow.get_session_history(session_id)

    if meta is None and history.get("message_count", 0) == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )

    return SessionHistoryResponse(
        session_id=session_id,
        student_id=meta.student_id if meta else history.get("student_id"),
        title=meta.title if meta else None,
        last_intent=(meta.last_intent if meta else None) or history.get("last_intent"),
        message_count=history.get("message_count", meta.message_count if meta else 0),
        messages=history.get("messages", []),
        created_at=meta.created_at.isoformat() if meta and meta.created_at else None,
        updated_at=meta.updated_at.isoformat() if meta and meta.updated_at else None,
    )


@router.get("/mcp/tools", tags=["MCP"])
def list_mcp_tools_endpoint() -> dict[str, Any]:
    """Discover tools exposed by the standalone FastMCP STDIO server."""
    try:
        tools = discover_mcp_tools()
        return {"connected": True, "tool_count": len(tools), "tools": tools}
    except Exception as exc:
        logger.warning("MCP tool discovery failed: %s", exc)
        return {"connected": False, "tool_count": 0, "tools": [], "error": str(exc)}

