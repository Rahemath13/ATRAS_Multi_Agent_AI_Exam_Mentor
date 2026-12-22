"""Deterministic automated study-plan generation and validation service."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from sqlalchemy.orm import Session

from app.database.repository import get_latest_performance_analysis, save_study_plan

MAX_SCHEDULE_DAYS = 90


def _compute_subject_weights(
    all_subjects: list[str],
    weak_subjects: list[str],
    subject_percentages: dict[str, float] | None = None,
) -> dict[str, float]:
    """Assign higher priority weights to weaker subjects."""
    weak_set = {s.lower() for s in weak_subjects}
    weights: dict[str, float] = {}
    for subject in all_subjects:
        pct = (subject_percentages or {}).get(subject)
        if subject.lower() in weak_set:
            base = 3.0
        elif pct is not None and pct < 70:
            base = 2.0
        elif pct is not None and pct < 85:
            base = 1.4
        else:
            base = 1.0
        if pct is not None:
            gap_bonus = max(0.0, (100.0 - pct) / 100.0)
            weights[subject] = round(base + gap_bonus, 3)
        else:
            weights[subject] = base
    return weights


def _round_to_quarter(hours: float) -> float:
    return round(round(hours * 4) / 4, 2)


def validate_study_plan(
    schedule: list[dict[str, Any]],
    daily_hours: float,
    exam_date: date,
    start_date: date,
) -> tuple[bool, list[str]]:
    """Verify deterministic schedule constraints."""
    errors: list[str] = []
    if not schedule:
        errors.append("Schedule must contain at least one day.")
        return False, errors

    for day_entry in schedule:
        day_date = date.fromisoformat(day_entry["date"])
        if day_date < start_date:
            errors.append(f"Date {day_date.isoformat()} is before start_date {start_date.isoformat()}.")
        if day_date > exam_date:
            errors.append(f"Date {day_date.isoformat()} exceeds exam_date {exam_date.isoformat()}.")

        sessions = day_entry.get("sessions", [])
        total_day_hours = round(sum(float(s["duration_hours"]) for s in sessions), 2)
        if total_day_hours > round(daily_hours + 1e-6, 2):
            errors.append(
                f"Date {day_date.isoformat()} allocates {total_day_hours}h, "
                f"exceeding daily limit of {daily_hours}h."
            )
        if abs(total_day_hours - float(day_entry["total_hours"])) > 0.01:
            errors.append(
                f"Date {day_date.isoformat()} total_hours mismatch: "
                f"declared={day_entry['total_hours']}, sum={total_day_hours}."
            )
        for s in sessions:
            if float(s["duration_hours"]) <= 0:
                errors.append(f"Non-positive session duration on {day_date.isoformat()}.")

    return len(errors) == 0, errors


def generate_study_plan(
    student_id: str,
    exam_date: date,
    daily_hours: float,
    weak_subjects: list[str] | None = None,
    all_subjects: list[str] | None = None,
    priority_topics: dict[str, list[str]] | None = None,
    subject_percentages: dict[str, float] | None = None,
    completed_topics: dict[str, list[str]] | None = None,
    start_date: date | None = None,
    db: Session | None = None,
) -> dict[str, Any]:
    """Create a validated daily study plan prioritizing weak subjects and topics."""
    clean_student_id = student_id.strip()
    if not clean_student_id:
        raise ValueError("student_id is required.")
    if daily_hours <= 0 or daily_hours > 16:
        raise ValueError("daily_hours must be greater than 0 and at most 16.")

    today = start_date or date.today()
    if exam_date < today:
        raise ValueError(
            f"exam_date ({exam_date.isoformat()}) cannot be earlier than start_date ({today.isoformat()})."
        )

    # Pull stored performance automatically if weak subjects weren't supplied
    derived_weak = list(weak_subjects or [])
    derived_topics: dict[str, list[str]] = {
        k: list(v) for k, v in (priority_topics or {}).items()
    }
    derived_pcts: dict[str, float] = dict(subject_percentages or {})
    subjects: list[str] = list(all_subjects or [])

    if db is not None and (not derived_weak and not subjects):
        latest = get_latest_performance_analysis(db, clean_student_id)
        if latest is not None:
            derived_weak = list(latest.weak_subjects or [])
            if not derived_topics and latest.weak_topics:
                derived_topics = {k: list(v) for k, v in latest.weak_topics.items()}
            if latest.subject_breakdown:
                subjects = list(latest.subject_breakdown.keys())
                derived_pcts = {
                    s: float(info["percentage"])
                    for s, info in latest.subject_breakdown.items()
                }

    # Combine subject list preserving order
    combined_subjects: list[str] = []
    for item in subjects + derived_weak + list(derived_topics.keys()):
        s = item.strip()
        if s and s not in combined_subjects:
            combined_subjects.append(s)

    if not combined_subjects:
        combined_subjects = ["Core Syllabus Review"]
        derived_weak = ["Core Syllabus Review"]

    total_available_days = (exam_date - today).days + 1
    days_to_plan = min(total_available_days, MAX_SCHEDULE_DAYS)
    truncated = total_available_days > MAX_SCHEDULE_DAYS

    weights = _compute_subject_weights(combined_subjects, derived_weak, derived_pcts)
    ordered_subjects = sorted(
        combined_subjects, key=lambda s: weights[s], reverse=True
    )

    completed_lookup = {
        k: {t.lower() for t in v} for k, v in (completed_topics or {}).items()
    }

    schedule: list[dict[str, Any]] = []
    subject_totals: dict[str, float] = {s: 0.0 for s in ordered_subjects}

    # Distribute study, practice, and revision sessions across days
    topic_cursors: dict[str, int] = {s: 0 for s in ordered_subjects}

    for day_idx in range(days_to_plan):
        current_date = today + timedelta(days=day_idx)
        is_final_revision = day_idx == days_to_plan - 1 and days_to_plan > 1
        is_checkpoint_day = (day_idx + 1) % 7 == 0 and not is_final_revision

        sessions: list[dict[str, Any]] = []
        remaining_hours = float(daily_hours)

        if is_final_revision:
            # Final day before exam: full consolidated revision + light mock check
            rev_hours = _round_to_quarter(daily_hours * 0.6)
            practice_hours = round(daily_hours - rev_hours, 2)
            focus_subjects = derived_weak or ordered_subjects[:2]
            if rev_hours > 0:
                sessions.append(
                    {
                        "subject": ", ".join(focus_subjects[:3]),
                        "topic": "Formula sheets, summaries & high-weight concepts",
                        "session_type": "revision",
                        "priority": "high",
                        "duration_hours": rev_hours,
                    }
                )
            if practice_hours > 0:
                sessions.append(
                    {
                        "subject": "All Subjects",
                        "topic": "Quick timed recall & error-log review",
                        "session_type": "practice",
                        "priority": "high",
                        "duration_hours": practice_hours,
                    }
                )
        else:
            # Reserve 20-25% of each day for revision/practice
            revision_budget = _round_to_quarter(daily_hours * (0.35 if is_checkpoint_day else 0.2))
            if revision_budget >= daily_hours:
                revision_budget = 0.0
            study_budget = round(daily_hours - revision_budget, 2)

            # Pick up to 2–3 priority subjects rotated daily with strong bias to weak subjects
            max_slots = 1 if study_budget < 1.25 else (2 if study_budget < 3.5 else 3)
            rotated = (
                ordered_subjects[day_idx % len(ordered_subjects) :]
                + ordered_subjects[: day_idx % len(ordered_subjects)]
            )
            # Always keep top weak subject in slot 0 when available
            chosen: list[str] = []
            if derived_weak:
                top_weak = derived_weak[day_idx % len(derived_weak)]
                if top_weak in ordered_subjects:
                    chosen.append(top_weak)
            for s in rotated:
                if len(chosen) >= max_slots:
                    break
                if s not in chosen:
                    chosen.append(s)

            weight_sum = sum(weights[s] for s in chosen)
            allocated_so_far = 0.0
            for idx, subj in enumerate(chosen):
                if idx == len(chosen) - 1:
                    dur = round(study_budget - allocated_so_far, 2)
                else:
                    dur = _round_to_quarter(study_budget * (weights[subj] / weight_sum))
                    dur = max(0.25, min(dur, round(study_budget - allocated_so_far, 2)))
                if dur <= 0:
                    continue
                allocated_so_far = round(allocated_so_far + dur, 2)

                pending_topics = [
                    t
                    for t in derived_topics.get(subj, [])
                    if t.lower() not in completed_lookup.get(subj, set())
                ]
                if pending_topics:
                    topic = pending_topics[topic_cursors[subj] % len(pending_topics)]
                    topic_cursors[subj] += 1
                else:
                    topic = (
                        f"Core fundamentals & problem solving ({subj})"
                        if subj in derived_weak
                        else f"Concept review & applied exercises ({subj})"
                    )

                session_type = "practice" if (day_idx + idx) % 2 == 1 else "study"
                priority = "high" if subj in derived_weak else "medium"
                sessions.append(
                    {
                        "subject": subj,
                        "topic": topic,
                        "session_type": session_type,
                        "priority": priority,
                        "duration_hours": dur,
                    }
                )
                subject_totals[subj] = round(subject_totals.get(subj, 0.0) + dur, 2)
                remaining_hours = round(remaining_hours - dur, 2)

            if remaining_hours >= 0.25:
                rev_subject = derived_weak[day_idx % len(derived_weak)] if derived_weak else ordered_subjects[0]
                rev_type = "mock_practice" if is_checkpoint_day else "revision"
                rev_topic = (
                    "Weekly timed practice test & weak-area diagnosis"
                    if is_checkpoint_day
                    else f"Active recall & flashcards ({rev_subject})"
                )
                sessions.append(
                    {
                        "subject": rev_subject,
                        "topic": rev_topic,
                        "session_type": rev_type,
                        "priority": "high" if rev_subject in derived_weak else "medium",
                        "duration_hours": remaining_hours,
                    }
                )
                subject_totals[rev_subject] = round(
                    subject_totals.get(rev_subject, 0.0) + remaining_hours, 2
                )

        day_total = round(sum(s["duration_hours"] for s in sessions), 2)
        schedule.append(
            {
                "day": day_idx + 1,
                "date": current_date.isoformat(),
                "total_hours": day_total,
                "sessions": sessions,
            }
        )

    is_valid, validation_errors = validate_study_plan(
        schedule=schedule,
        daily_hours=daily_hours,
        exam_date=exam_date,
        start_date=today,
    )
    if not is_valid:
        raise ValueError(f"Generated study plan failed validation: {'; '.join(validation_errors)}")

    total_hours = round(sum(d["total_hours"] for d in schedule), 2)
    result: dict[str, Any] = {
        "student_id": clean_student_id,
        "start_date": today.isoformat(),
        "exam_date": exam_date.isoformat(),
        "daily_hours": round(float(daily_hours), 2),
        "total_days": len(schedule),
        "total_hours": total_hours,
        "truncated_to_max_days": truncated,
        "weak_subjects": derived_weak,
        "priority_topics": derived_topics,
        "subject_priorities": {
            s: ("high" if s in derived_weak else "medium") for s in ordered_subjects
        },
        "subject_hour_allocation": subject_totals,
        "validation_passed": is_valid,
        "validation_errors": validation_errors,
        "schedule": schedule,
    }

    if db is not None:
        record = save_study_plan(
            db=db,
            student_id=clean_student_id,
            exam_date=exam_date,
            daily_hours=float(daily_hours),
            total_days=len(schedule),
            total_hours=total_hours,
            weak_subjects=derived_weak,
            priority_topics=derived_topics,
            schedule=schedule,
            validation_passed=is_valid,
        )
        result["plan_id"] = record.id

    return result

