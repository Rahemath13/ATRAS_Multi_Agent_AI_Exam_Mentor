"""SQLAlchemy ORM models for ATRAS Multi-Agent AI Exam Mentor."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Student(Base):
    """Student profile record."""

    __tablename__ = "students"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    scores: Mapped[list[SubjectScore]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )
    analyses: Mapped[list[PerformanceAnalysisRecord]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )
    study_plans: Mapped[list[StudyPlanRecord]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )
    sessions: Mapped[list[SessionMetadata]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )


class SubjectScore(Base):
    """Individual subject (and optional topic) score recorded for a student."""

    __tablename__ = "subject_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("students.id", ondelete="CASCADE"), index=True
    )
    subject: Mapped[str] = mapped_column(String(120), index=True)
    score: Mapped[float] = mapped_column(Float)
    max_score: Mapped[float] = mapped_column(Float, default=100.0)
    percentage: Mapped[float] = mapped_column(Float)
    topic_scores: Mapped[dict[str, float] | None] = mapped_column(JSON, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    student: Mapped[Student] = relationship(back_populates="scores")


class PerformanceAnalysisRecord(Base):
    """Persisted result of a deterministic student performance analysis."""

    __tablename__ = "performance_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("students.id", ondelete="CASCADE"), index=True
    )
    average_percentage: Mapped[float] = mapped_column(Float)
    subject_breakdown: Mapped[dict[str, Any]] = mapped_column(JSON)
    weak_subjects: Mapped[list[str]] = mapped_column(JSON)
    strong_subjects: Mapped[list[str]] = mapped_column(JSON)
    weak_topics: Mapped[dict[str, list[str]]] = mapped_column(JSON, default=dict)
    recommendations: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    student: Mapped[Student] = relationship(back_populates="analyses")


class StudyPlanRecord(Base):
    """Persisted generated study plan validated against constraints."""

    __tablename__ = "study_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("students.id", ondelete="CASCADE"), index=True
    )
    exam_date: Mapped[date] = mapped_column(Date)
    daily_hours: Mapped[float] = mapped_column(Float)
    total_days: Mapped[int] = mapped_column(Integer)
    total_hours: Mapped[float] = mapped_column(Float)
    weak_subjects: Mapped[list[str]] = mapped_column(JSON)
    priority_topics: Mapped[dict[str, list[str]]] = mapped_column(JSON, default=dict)
    schedule: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    validation_passed: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    student: Mapped[Student] = relationship(back_populates="study_plans")


class SessionMetadata(Base):
    """Conversation session metadata enforcing student-session isolation."""

    __tablename__ = "session_metadata"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    student_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("students.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    last_intent: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    student: Mapped[Student] = relationship(back_populates="sessions")


class SyllabusDocument(Base):
    """Metadata registry for ingested syllabus PDFs."""

    __tablename__ = "syllabus_documents"
    __table_args__ = (UniqueConstraint("stored_filename", name="uq_syllabus_stored_filename"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    subject: Mapped[str] = mapped_column(String(120), default="General")
    page_count: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    sha256_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

