"""Repository functions for database operations with student data isolation."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.database.models import (
    PerformanceAnalysisRecord,
    SessionMetadata,
    Student,
    StudyPlanRecord,
    SubjectScore,
    SyllabusDocument,
)


class SessionOwnershipError(PermissionError):
    """Raised when a student tries to access another student's session."""


def get_or_create_student(db: Session, student_id: str, name: str | None = None) -> Student:
    """Fetch a student by ID or create a new record."""
    clean_id = student_id.strip()
    student = db.get(Student, clean_id)
    if student is None:
        student = Student(id=clean_id, name=name)
        db.add(student)
        db.commit()
        db.refresh(student)
    elif name and not student.name:
        student.name = name
        db.commit()
        db.refresh(student)
    return student


def save_subject_scores(
    db: Session,
    student_id: str,
    scores: dict[str, float],
    max_score: float = 100.0,
    topic_scores: dict[str, dict[str, float]] | None = None,
) -> list[SubjectScore]:
    """Persist subject scores for a student."""
    get_or_create_student(db, student_id)
    created: list[SubjectScore] = []
    for subject, score in scores.items():
        pct = round((float(score) / float(max_score)) * 100.0, 2)
        record = SubjectScore(
            student_id=student_id,
            subject=subject.strip(),
            score=float(score),
            max_score=float(max_score),
            percentage=pct,
            topic_scores=(topic_scores or {}).get(subject),
        )
        db.add(record)
        created.append(record)
    db.commit()
    return created


def get_latest_subject_scores(db: Session, student_id: str) -> dict[str, float]:
    """Return latest percentage score per subject for a student."""
    stmt = (
        select(SubjectScore)
        .where(SubjectScore.student_id == student_id)
        .order_by(desc(SubjectScore.recorded_at), desc(SubjectScore.id))
    )
    rows = db.scalars(stmt).all()
    latest: dict[str, float] = {}
    for row in rows:
        if row.subject not in latest:
            latest[row.subject] = row.percentage
    return latest


def save_performance_analysis(
    db: Session,
    student_id: str,
    average_percentage: float,
    subject_breakdown: dict[str, Any],
    weak_subjects: list[str],
    strong_subjects: list[str],
    weak_topics: dict[str, list[str]],
    recommendations: list[str],
) -> PerformanceAnalysisRecord:
    """Persist a performance analysis snapshot."""
    get_or_create_student(db, student_id)
    record = PerformanceAnalysisRecord(
        student_id=student_id,
        average_percentage=average_percentage,
        subject_breakdown=subject_breakdown,
        weak_subjects=weak_subjects,
        strong_subjects=strong_subjects,
        weak_topics=weak_topics,
        recommendations=recommendations,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_latest_performance_analysis(
    db: Session, student_id: str
) -> PerformanceAnalysisRecord | None:
    """Return the most recent performance analysis for a student."""
    stmt = (
        select(PerformanceAnalysisRecord)
        .where(PerformanceAnalysisRecord.student_id == student_id)
        .order_by(desc(PerformanceAnalysisRecord.created_at), desc(PerformanceAnalysisRecord.id))
        .limit(1)
    )
    return db.scalars(stmt).first()


def save_study_plan(
    db: Session,
    student_id: str,
    exam_date: date,
    daily_hours: float,
    total_days: int,
    total_hours: float,
    weak_subjects: list[str],
    priority_topics: dict[str, list[str]],
    schedule: list[dict[str, Any]],
    validation_passed: bool,
) -> StudyPlanRecord:
    """Persist a validated study plan."""
    get_or_create_student(db, student_id)
    record = StudyPlanRecord(
        student_id=student_id,
        exam_date=exam_date,
        daily_hours=daily_hours,
        total_days=total_days,
        total_hours=total_hours,
        weak_subjects=weak_subjects,
        priority_topics=priority_topics,
        schedule=schedule,
        validation_passed=validation_passed,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_latest_study_plan(db: Session, student_id: str) -> StudyPlanRecord | None:
    """Return the latest study plan for a student."""
    stmt = (
        select(StudyPlanRecord)
        .where(StudyPlanRecord.student_id == student_id)
        .order_by(desc(StudyPlanRecord.created_at), desc(StudyPlanRecord.id))
        .limit(1)
    )
    return db.scalars(stmt).first()


def ensure_session_ownership(
    db: Session,
    session_id: str,
    student_id: str,
    title: str | None = None,
) -> SessionMetadata:
    """Ensure a session belongs to the given student, creating it if missing."""
    get_or_create_student(db, student_id)
    meta = db.get(SessionMetadata, session_id)
    if meta is None:
        meta = SessionMetadata(
            session_id=session_id,
            student_id=student_id,
            title=title,
            message_count=0,
        )
        db.add(meta)
        db.commit()
        db.refresh(meta)
        return meta

    if meta.student_id != student_id:
        raise SessionOwnershipError(
            f"Session '{session_id}' does not belong to student '{student_id}'."
        )
    return meta


def touch_session_metadata(
    db: Session,
    session_id: str,
    student_id: str,
    last_intent: str | None = None,
    increment_messages: int = 2,
    title: str | None = None,
) -> SessionMetadata:
    """Update session metadata after a chat turn."""
    meta = ensure_session_ownership(db, session_id=session_id, student_id=student_id, title=title)
    meta.message_count += increment_messages
    if last_intent:
        meta.last_intent = last_intent
    if title and not meta.title:
        meta.title = title[:180]
    meta.updated_at = datetime.now(UTC)
    db.commit()
    db.refresh(meta)
    return meta


def get_session_metadata(
    db: Session, session_id: str, student_id: str | None = None
) -> SessionMetadata | None:
    """Fetch session metadata, optionally enforcing student ownership."""
    meta = db.get(SessionMetadata, session_id)
    if meta is None:
        return None
    if student_id is not None and meta.student_id != student_id:
        raise SessionOwnershipError(
            f"Session '{session_id}' does not belong to student '{student_id}'."
        )
    return meta


def register_syllabus_document(
    db: Session,
    original_filename: str,
    stored_filename: str,
    subject: str,
    page_count: int,
    chunk_count: int,
    file_size_bytes: int,
    sha256_hash: str | None = None,
) -> SyllabusDocument:
    """Insert or update metadata for an ingested syllabus document."""
    stmt = select(SyllabusDocument).where(SyllabusDocument.stored_filename == stored_filename)
    doc = db.scalars(stmt).first()
    if doc is None:
        doc = SyllabusDocument(
            original_filename=original_filename,
            stored_filename=stored_filename,
            subject=subject,
            page_count=page_count,
            chunk_count=chunk_count,
            file_size_bytes=file_size_bytes,
            sha256_hash=sha256_hash,
        )
        db.add(doc)
    else:
        doc.original_filename = original_filename
        doc.subject = subject
        doc.page_count = page_count
        doc.chunk_count = chunk_count
        doc.file_size_bytes = file_size_bytes
        doc.sha256_hash = sha256_hash
        doc.ingested_at = datetime.now(UTC)
    db.commit()
    db.refresh(doc)
    return doc


def list_syllabus_documents(db: Session) -> list[SyllabusDocument]:
    """List registered syllabus documents ordered by ingestion time descending."""
    stmt = select(SyllabusDocument).order_by(desc(SyllabusDocument.ingested_at))
    return list(db.scalars(stmt).all())

