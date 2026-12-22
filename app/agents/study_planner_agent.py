"""Study Planner Agent: extracts constraints and generates a validated schedule."""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from typing import Any

from app.tools.app_tools import study_plan_generation_tool

logger = logging.getLogger(__name__)

_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_DAYS_RE = re.compile(r"\bin\s+(\d{1,3})\s+days?\b", re.IGNORECASE)


def parse_study_constraints(text: str) -> tuple[float, date]:
    """Extract daily study hours and target exam date with safe defaults."""
    daily_hours = 3.0
    m_hours = _HOURS_RE.search(text)
    if m_hours:
        parsed_hours = float(m_hours.group(1))
        if 0.5 <= parsed_hours <= 16.0:
            daily_hours = parsed_hours

    exam_dt = date.today() + timedelta(days=7)
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        try:
            candidate = date.fromisoformat(m_iso.group(1))
            if candidate >= date.today():
                exam_dt = candidate
        except ValueError:
            pass
    else:
        m_days = _DAYS_RE.search(text)
        if m_days:
            days = max(1, min(int(m_days.group(1)), 90))
            exam_dt = date.today() + timedelta(days=days)

    return daily_hours, exam_dt


def run_study_planner_agent(
    student_id: str,
    user_message: str,
    performance_result: dict[str, Any] | None = None,
    daily_hours: float | None = None,
    exam_date: date | None = None,
) -> dict[str, Any]:
    """Generate a validated, personalized daily study plan persisted to SQLite."""
    parsed_hours, parsed_date = parse_study_constraints(user_message)
    hours = float(daily_hours) if daily_hours is not None else parsed_hours
    target_date = exam_date or parsed_date

    weak_subjects: list[str] | None = None
    all_subjects: list[str] | None = None
    priority_topics: dict[str, list[str]] | None = None
    subject_percentages: dict[str, float] | None = None

    if performance_result and "error" not in performance_result:
        weak_subjects = performance_result.get("weak_subjects") or None
        priority_topics = performance_result.get("weak_topics") or None
        breakdown = performance_result.get("subject_breakdown") or {}
        if breakdown:
            all_subjects = list(breakdown.keys())

    try:
        return study_plan_generation_tool.invoke(
            {
                "student_id": student_id,
                "exam_date": target_date.isoformat(),
                "daily_hours": hours,
                "weak_subjects": weak_subjects,
                "all_subjects": all_subjects,
                "priority_topics": priority_topics,
            }
        )
    except Exception as exc:
        logger.warning("Study planner agent failed: %s", exc)
        return {"student_id": student_id, "error": str(exc)}

