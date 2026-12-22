"""Tests for deterministic performance analysis and validated study-plan generation."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.database.repository import get_latest_performance_analysis, get_latest_study_plan
from app.services.performance_service import PerformanceThresholds, analyze_performance
from app.services.study_plan_service import generate_study_plan, validate_study_plan


def test_performance_analysis_matches_spec_and_persists(db_session) -> None:
    scores = {
        "Python": 85,
        "Statistics": 45,
        "Machine Learning": 60,
        "Deep Learning": 40,
    }
    topic_scores = {
        "Statistics": {"Bayes Theorem": 35, "Hypothesis Testing": 55, "Distributions": 80},
    }
    result = analyze_performance(
        student_id="student_001",
        scores=scores,
        topic_scores=topic_scores,
        db=db_session,
    )

    assert result["student_id"] == "student_001"
    assert result["average_percentage"] == 57.5
    assert result["weak_subjects"] == ["Statistics", "Deep Learning"]
    assert result["moderate_subjects"] == ["Machine Learning"]
    assert result["strong_subjects"] == ["Python"]
    assert result["weak_topics"]["Statistics"] == ["Bayes Theorem", "Hypothesis Testing"]
    assert result["recommendations"]

    saved = get_latest_performance_analysis(db_session, "student_001")
    assert saved is not None
    assert saved.weak_subjects == ["Statistics", "Deep Learning"]


def test_performance_analysis_custom_thresholds_and_validation() -> None:
    custom = PerformanceThresholds(needs_improvement=60, moderate=75, good=90)
    res = analyze_performance(
        student_id="s2",
        scores={"Python": 85, "Statistics": 55},
        thresholds=custom,
    )
    assert res["weak_subjects"] == ["Statistics"]
    assert res["good_subjects"] == ["Python"]
    assert res["strong_subjects"] == []

    with pytest.raises(ValueError):
        analyze_performance(student_id="s2", scores={"Python": 120})

    with pytest.raises(ValueError):
        analyze_performance(student_id="s2", scores={})


def test_study_plan_validation_and_persistence(db_session) -> None:
    today = date.today()
    exam = today + timedelta(days=5)
    plan = generate_study_plan(
        student_id="student_001",
        exam_date=exam,
        daily_hours=3.0,
        weak_subjects=["Statistics", "Deep Learning"],
        all_subjects=["Python", "Statistics", "Machine Learning", "Deep Learning"],
        priority_topics={"Statistics": ["Bayes Theorem", "Hypothesis Testing"]},
        start_date=today,
        db=db_session,
    )

    assert plan["validation_passed"] is True
    assert plan["total_days"] == 6
    assert plan["total_hours"] <= 18.0
    for day in plan["schedule"]:
        assert day["total_hours"] <= 3.0
        assert date.fromisoformat(day["date"]) <= exam

    # Weak subjects must receive more hours than strong subject
    alloc = plan["subject_hour_allocation"]
    assert alloc["Statistics"] > alloc.get("Python", 0.0)

    saved = get_latest_study_plan(db_session, "student_001")
    assert saved is not None
    assert saved.validation_passed is True


def test_study_plan_rejects_invalid_constraints() -> None:
    today = date.today()
    with pytest.raises(ValueError):
        generate_study_plan(
            student_id="student_001",
            exam_date=today - timedelta(days=1),
            daily_hours=3.0,
            start_date=today,
        )

    with pytest.raises(ValueError):
        generate_study_plan(
            student_id="student_001",
            exam_date=today + timedelta(days=3),
            daily_hours=20.0,
            start_date=today,
        )

    bad_schedule = [
        {
            "date": today.isoformat(),
            "total_hours": 5.0,
            "sessions": [{"subject": "Math", "duration_hours": 5.0}],
        }
    ]
    valid, errors = validate_study_plan(
        schedule=bad_schedule,
        daily_hours=3.0,
        exam_date=today + timedelta(days=2),
        start_date=today,
    )
    assert valid is False
    assert any("exceeding daily limit" in e for e in errors)

