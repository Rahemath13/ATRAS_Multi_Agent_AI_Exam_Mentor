"""Deterministic student performance analysis service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.repository import (
    get_latest_performance_analysis,
    get_latest_subject_scores,
    save_performance_analysis,
    save_subject_scores,
)


@dataclass(frozen=True)
class PerformanceThresholds:
    """Configurable percentage thresholds for subject classification."""

    needs_improvement: float = 50.0
    moderate: float = 70.0
    good: float = 85.0

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> PerformanceThresholds:
        cfg = settings or get_settings()
        return cls(
            needs_improvement=cfg.threshold_needs_improvement,
            moderate=cfg.threshold_moderate,
            good=cfg.threshold_good,
        )


def classify_percentage(percentage: float, thresholds: PerformanceThresholds) -> str:
    """Classify a numeric percentage deterministically."""
    if percentage < thresholds.needs_improvement:
        return "Needs improvement"
    if percentage < thresholds.moderate:
        return "Moderate"
    if percentage < thresholds.good:
        return "Good"
    return "Strong"


def _build_recommendations(
    subject_breakdown: dict[str, dict[str, Any]],
    weak_subjects: list[str],
    moderate_subjects: list[str],
    strong_subjects: list[str],
    weak_topics: dict[str, list[str]],
) -> list[str]:
    """Generate actionable, deterministic study recommendations."""
    recommendations: list[str] = []

    for subject in weak_subjects:
        pct = subject_breakdown[subject]["percentage"]
        topics = weak_topics.get(subject, [])
        if topics:
            topic_list = ", ".join(topics)
            recommendations.append(
                f"Prioritize {subject} ({pct:.1f}%): revise core fundamentals and practice {topic_list}."
            )
        else:
            recommendations.append(
                f"Prioritize {subject} ({pct:.1f}%): revise core fundamentals and solve timed practice questions."
            )

    for subject in moderate_subjects:
        pct = subject_breakdown[subject]["percentage"]
        topics = weak_topics.get(subject, [])
        if topics:
            topic_list = ", ".join(topics)
            recommendations.append(
                f"Strengthen {subject} ({pct:.1f}%): target weaker topics ({topic_list}) with mixed problem sets."
            )
        else:
            recommendations.append(
                f"Strengthen {subject} ({pct:.1f}%): practice application-level problems to reach the Good/Strong band."
            )

    if strong_subjects:
        strong_list = ", ".join(strong_subjects)
        recommendations.append(
            f"Maintain {strong_list} with brief spaced-repetition reviews and mock-test sections."
        )

    if not recommendations:
        recommendations.append("Continue balanced revision across all subjects.")

    return recommendations


def validate_scores(scores: dict[str, float], max_score: float = 100.0) -> dict[str, float]:
    """Validate incoming student scores strictly."""
    if not scores:
        raise ValueError("At least one subject score must be provided.")
    if max_score <= 0:
        raise ValueError("max_score must be greater than zero.")

    cleaned: dict[str, float] = {}
    for raw_subject, raw_score in scores.items():
        subject = str(raw_subject).strip()
        if not subject:
            raise ValueError("Subject names cannot be empty.")
        try:
            value = float(raw_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid score for subject '{subject}': {raw_score}") from exc
        if value < 0 or value > max_score:
            raise ValueError(
                f"Score for '{subject}' ({value}) must be between 0 and {max_score}."
            )
        cleaned[subject] = value
    return cleaned


def analyze_performance(
    student_id: str,
    scores: dict[str, float],
    max_score: float = 100.0,
    topic_scores: dict[str, dict[str, float]] | None = None,
    thresholds: PerformanceThresholds | None = None,
    db: Session | None = None,
) -> dict[str, Any]:
    """Run deterministic subject-wise performance analysis and optionally persist."""
    clean_student_id = student_id.strip()
    if not clean_student_id:
        raise ValueError("student_id is required.")

    clean_scores = validate_scores(scores, max_score=max_score)
    active_thresholds = thresholds or PerformanceThresholds.from_settings()

    subject_breakdown: dict[str, dict[str, Any]] = {}
    weak_subjects: list[str] = []
    moderate_subjects: list[str] = []
    good_subjects: list[str] = []
    strong_subjects: list[str] = []
    weak_topics: dict[str, list[str]] = {}

    percentages: list[float] = []
    for subject, raw_score in clean_scores.items():
        pct = round((raw_score / max_score) * 100.0, 2)
        level = classify_percentage(pct, active_thresholds)
        percentages.append(pct)

        subject_weak_topics: list[str] = []
        if topic_scores and subject in topic_scores:
            for topic, t_score in topic_scores[subject].items():
                t_val = float(t_score)
                if t_val < 0 or t_val > max_score:
                    raise ValueError(
                        f"Topic score for '{subject} -> {topic}' ({t_val}) "
                        f"must be between 0 and {max_score}."
                    )
                t_pct = round((t_val / max_score) * 100.0, 2)
                if t_pct < active_thresholds.moderate:
                    subject_weak_topics.append(topic.strip())
        if subject_weak_topics:
            weak_topics[subject] = subject_weak_topics

        subject_breakdown[subject] = {
            "score": raw_score,
            "max_score": max_score,
            "percentage": pct,
            "classification": level,
            "weak_topics": subject_weak_topics,
        }

        if pct < active_thresholds.needs_improvement:
            weak_subjects.append(subject)
        elif pct < active_thresholds.moderate:
            moderate_subjects.append(subject)
        elif pct < active_thresholds.good:
            good_subjects.append(subject)
        else:
            strong_subjects.append(subject)

    average_percentage = round(sum(percentages) / len(percentages), 2)
    overall_classification = classify_percentage(average_percentage, active_thresholds)
    recommendations = _build_recommendations(
        subject_breakdown=subject_breakdown,
        weak_subjects=weak_subjects,
        moderate_subjects=moderate_subjects,
        strong_subjects=strong_subjects,
        weak_topics=weak_topics,
    )

    result: dict[str, Any] = {
        "student_id": clean_student_id,
        "average_percentage": average_percentage,
        "overall_classification": overall_classification,
        "thresholds": {
            "needs_improvement_below": active_thresholds.needs_improvement,
            "moderate_below": active_thresholds.moderate,
            "good_below": active_thresholds.good,
            "strong_at_or_above": active_thresholds.good,
        },
        "subject_breakdown": subject_breakdown,
        "weak_subjects": weak_subjects,
        "moderate_subjects": moderate_subjects,
        "good_subjects": good_subjects,
        "strong_subjects": strong_subjects,
        "weak_topics": weak_topics,
        "recommendations": recommendations,
    }

    if db is not None:
        save_subject_scores(
            db=db,
            student_id=clean_student_id,
            scores=clean_scores,
            max_score=max_score,
            topic_scores=topic_scores,
        )
        record = save_performance_analysis(
            db=db,
            student_id=clean_student_id,
            average_percentage=average_percentage,
            subject_breakdown=subject_breakdown,
            weak_subjects=weak_subjects,
            strong_subjects=strong_subjects,
            weak_topics=weak_topics,
            recommendations=recommendations,
        )
        result["analysis_id"] = record.id

    return result


def get_student_performance_snapshot(db: Session, student_id: str) -> dict[str, Any]:
    """Retrieve latest stored scores and performance analysis for a student."""
    clean_id = student_id.strip()
    scores = get_latest_subject_scores(db, clean_id)
    latest = get_latest_performance_analysis(db, clean_id)

    if latest is None and not scores:
        return {
            "student_id": clean_id,
            "found": False,
            "message": f"No performance records found for student '{clean_id}'.",
            "scores": {},
            "weak_subjects": [],
            "strong_subjects": [],
            "weak_topics": {},
            "recommendations": [],
        }

    if latest is not None:
        return {
            "student_id": clean_id,
            "found": True,
            "analysis_id": latest.id,
            "average_percentage": latest.average_percentage,
            "scores": scores,
            "subject_breakdown": latest.subject_breakdown,
            "weak_subjects": latest.weak_subjects,
            "strong_subjects": latest.strong_subjects,
            "weak_topics": latest.weak_topics or {},
            "recommendations": latest.recommendations,
            "created_at": latest.created_at.isoformat() if latest.created_at else None,
        }

    return {
        "student_id": clean_id,
        "found": True,
        "scores": scores,
        "weak_subjects": [],
        "strong_subjects": [],
        "weak_topics": {},
        "recommendations": [],
    }

