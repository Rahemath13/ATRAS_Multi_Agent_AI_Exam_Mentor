"""Performance Analysis Agent: parses marks and invokes deterministic analysis service."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.tools.app_tools import (
    performance_analysis_tool,
    student_performance_lookup_tool,
)

logger = logging.getLogger(__name__)

_PAIR_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9 &/\-]{1,35}?)\s*[:=]\s*(\d{1,3}(?:\.\d+)?)\b"
)
_SPACE_PAIR_RE = re.compile(
    r"\b(Python|Statistics|Machine Learning|Deep Learning|Mathematics|Math|NLP|SQL|Data Science|Algorithms|Linear Algebra|Probability)\s+(\d{1,3}(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def extract_scores_from_text(text: str) -> dict[str, float]:
    """Extract subject:score pairs cleanly from free-form student messages."""
    scores: dict[str, float] = {}
    ignored_keys = {"hours", "hour", "days", "day", "date", "daily", "limit", "max", "id"}

    for match in _PAIR_RE.finditer(text):
        subj = match.group(1).strip(" ,;.-")
        # Strip repeated leading filler/connector words (e.g. "Analyze my marks Python")
        subj = re.sub(
            r"^(?:(?:analyze|analyse|check|evaluate|calculate|review|please|and|my|marks|scores|score|in|for|got|scored|are|of|with|the)\s+)+",
            "",
            subj,
            flags=re.IGNORECASE,
        ).strip()
        if not subj or subj.lower() in ignored_keys:
            continue
        val = float(match.group(2))
        if 0.0 <= val <= 100.0:
            scores[subj] = val

    if not scores:
        for match in _SPACE_PAIR_RE.finditer(text):
            subj = match.group(1).strip().title()
            val = float(match.group(2))
            if 0.0 <= val <= 100.0:
                scores[subj] = val

    return scores


def run_performance_agent(
    student_id: str,
    user_message: str,
    explicit_scores: dict[str, float] | None = None,
    max_score: float = 100.0,
) -> dict[str, Any]:
    """Run deterministic performance analysis via reusable tool (MCP-enabled with fallback)."""
    scores = explicit_scores or extract_scores_from_text(user_message)
    try:
        if scores:
            return performance_analysis_tool.invoke(
                {
                    "student_id": student_id,
                    "scores": scores,
                    "max_score": max_score,
                }
            )

        snapshot = student_performance_lookup_tool.invoke({"student_id": student_id})
        if snapshot.get("found"):
            return snapshot

        return {
            "student_id": student_id,
            "error": (
                "No subject scores were found in your message or database. "
                "Please provide marks like: Python: 85, Statistics: 45, "
                "Machine Learning: 60, Deep Learning: 40."
            ),
        }
    except Exception as exc:
        logger.warning("Performance agent failed: %s", exc)
        return {"student_id": student_id, "error": str(exc)}

