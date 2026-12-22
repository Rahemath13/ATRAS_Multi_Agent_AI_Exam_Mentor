"""Response Agent: formats structured outputs cleanly while preserving citations."""

from __future__ import annotations

from typing import Any


def _format_performance_section(perf: dict[str, Any]) -> str:
    if "error" in perf:
        return f"**Performance Analysis**: {perf['error']}"

    lines = [
        f"### Performance Analysis (`{perf.get('student_id', 'student')}`)",
    ]
    avg = perf.get("average_percentage")
    if avg is not None:
        band = perf.get("overall_classification", "")
        lines.append(f"- **Average**: {avg:.1f}% ({band})")

    breakdown = perf.get("subject_breakdown") or {}
    if breakdown:
        lines.append("- **Subject Breakdown**:")
        for subj, info in breakdown.items():
            lines.append(
                f"  - {subj}: **{info['percentage']:.1f}%** — {info['classification']}"
            )

    weak = perf.get("weak_subjects") or []
    strong = perf.get("strong_subjects") or []
    lines.append(f"- **Weak Subjects**: {', '.join(weak) if weak else 'None'}")
    lines.append(f"- **Strong Subjects**: {', '.join(strong) if strong else 'None'}")

    recs = perf.get("recommendations") or []
    if recs:
        lines.append("- **Recommendations**:")
        for rec in recs:
            lines.append(f"  - {rec}")

    return "\n".join(lines)


def _format_study_plan_section(plan: dict[str, Any]) -> str:
    if "error" in plan:
        return f"**Study Plan**: {plan['error']}"

    lines = [
        f"### Personalized Study Plan (`{plan.get('student_id', 'student')}`)",
        f"- **Window**: {plan.get('start_date')} → {plan.get('exam_date')} "
        f"({plan.get('total_days')} days)",
        f"- **Daily Cap**: {plan.get('daily_hours')}h/day "
        f"(Total: {plan.get('total_hours')}h, Validated: {plan.get('validation_passed')})",
    ]
    weak = plan.get("weak_subjects") or []
    if weak:
        lines.append(f"- **High-Priority Weak Subjects**: {', '.join(weak)}")

    schedule = plan.get("schedule") or []
    preview_days = schedule[:5]
    if preview_days:
        lines.append("- **Schedule Preview**:")
        for day in preview_days:
            session_summary = "; ".join(
                f"{s['subject']} ({s['duration_hours']}h {s['session_type']})"
                for s in day.get("sessions", [])
            )
            lines.append(
                f"  - **Day {day['day']} ({day['date']}, {day['total_hours']}h)**: {session_summary}"
            )
        if len(schedule) > len(preview_days):
            lines.append(
                f"  - _Showing first {len(preview_days)} of {len(schedule)} days. "
                "View the full timetable in the Study Planner tab._"
            )
    return "\n".join(lines)


def _format_citations_footer(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return ""
    seen: set[tuple[str, int]] = set()
    items: list[str] = []
    for c in citations:
        key = (c.get("source_filename", ""), int(c.get("page_number", 0)))
        if key in seen or not key[0]:
            continue
        seen.add(key)
        topic = f" ({c['topic']})" if c.get("topic") else ""
        items.append(f"- `{key[0]}` — p. {key[1]}{topic}")
    if not items:
        return ""
    return "\n\n**Sources**\n" + "\n".join(items)


def build_final_response(
    intent: str,
    rag_result: dict[str, Any] | None = None,
    performance_result: dict[str, Any] | None = None,
    study_plan_result: dict[str, Any] | None = None,
    general_answer: str | None = None,
    error: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Assemble final student-friendly response text and deduplicated citations."""
    if error:
        return f"I ran into an issue while processing your request: {error}", []

    sections: list[str] = []
    citations: list[dict[str, Any]] = []

    if rag_result:
        sections.append(rag_result.get("answer", ""))
        citations = list(rag_result.get("citations", []))
    if performance_result:
        sections.append(_format_performance_section(performance_result))
    if study_plan_result:
        sections.append(_format_study_plan_section(study_plan_result))
    if general_answer and not sections:
        sections.append(general_answer)

    if not sections:
        sections.append(
            "I can help you search your official exam syllabus, analyze your marks, "
            "or build a personalized study plan. How would you like to start?"
        )

    final_text = "\n\n".join(s for s in sections if s).strip()
    if citations:
        final_text += _format_citations_footer(citations)

    return final_text, citations

