"""Pydantic request and response schemas for the ATRAS FastAPI backend."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    rag_indexed: bool
    indexed_chunks: int
    llm_configured: bool
    mcp_enabled: bool
    mlflow_enabled: bool


class ChatRequest(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=64, examples=["student_001"])
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional unique session ID; auto-generated if omitted.",
    )
    message: str = Field(..., min_length=1, max_length=4000)
    scores: dict[str, float] | None = Field(
        default=None,
        description="Optional structured subject scores to attach to the chat turn.",
    )
    daily_hours: float | None = Field(default=None, gt=0, le=16)
    exam_date: date | None = None


class Citation(BaseModel):
    source_filename: str
    page_number: int
    subject: str | None = None
    topic: str | None = None
    score: float | None = None


class ChatResponse(BaseModel):
    student_id: str
    session_id: str
    intent: str
    route_reasoning: str = ""
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_passages: list[dict[str, Any]] = Field(default_factory=list)
    performance_result: dict[str, Any] | None = None
    study_plan_result: dict[str, Any] | None = None
    agent_trace: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class PerformanceAnalyzeRequest(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=64, examples=["student_001"])
    scores: dict[str, float] = Field(
        ...,
        min_length=1,
        examples=[
            {
                "Python": 85,
                "Statistics": 45,
                "Machine Learning": 60,
                "Deep Learning": 40,
            }
        ],
    )
    max_score: float = Field(default=100.0, gt=0)
    topic_scores: dict[str, dict[str, float]] | None = None


class StudyPlanGenerateRequest(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=64, examples=["student_001"])
    exam_date: date
    daily_hours: float = Field(..., gt=0, le=16, examples=[3.0])
    weak_subjects: list[str] | None = None
    all_subjects: list[str] | None = None
    priority_topics: dict[str, list[str]] | None = None
    completed_topics: dict[str, list[str]] | None = None


class UploadSyllabusResponse(BaseModel):
    original_filename: str
    stored_filename: str
    subject: str
    page_count: int
    non_empty_pages: int
    document_chunks: int
    file_size_bytes: int
    sha256_hash: str
    index: dict[str, Any]


class SessionHistoryResponse(BaseModel):
    session_id: str
    student_id: str | None = None
    title: str | None = None
    last_intent: str | None = None
    message_count: int = 0
    messages: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None

