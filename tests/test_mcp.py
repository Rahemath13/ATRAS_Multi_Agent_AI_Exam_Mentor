"""Real FastMCP STDIO server discovery and tool invocation tests."""

from __future__ import annotations

from datetime import date, timedelta

from app.tools.mcp_client import discover_mcp_tools, invoke_mcp_tool


def test_mcp_tool_discovery() -> None:
    tools = discover_mcp_tools(timeout_seconds=30)
    names = {t["name"] for t in tools}
    assert {
        "search_syllabus",
        "get_student_performance",
        "analyze_student_performance",
        "generate_study_plan",
    }.issubset(names)


def test_mcp_tool_invocations_and_validation() -> None:
    # 1. Analyze performance via MCP STDIO
    analysis_res = invoke_mcp_tool(
        "analyze_student_performance",
        {
            "student_id": "mcp_test_student",
            "scores": {"Python": 88, "Statistics": 42},
        },
        timeout_seconds=30,
    )
    assert analysis_res["is_error"] is False
    payload = analysis_res["payload"]
    assert payload["weak_subjects"] == ["Statistics"]
    assert payload["strong_subjects"] == ["Python"]

    # 2. Retrieve stored performance via MCP STDIO
    lookup_res = invoke_mcp_tool(
        "get_student_performance",
        {"student_id": "mcp_test_student"},
        timeout_seconds=30,
    )
    assert lookup_res["is_error"] is False
    assert lookup_res["payload"]["found"] is True

    # 3. Generate validated study plan via MCP STDIO
    plan_res = invoke_mcp_tool(
        "generate_study_plan",
        {
            "student_id": "mcp_test_student",
            "exam_date": (date.today() + timedelta(days=3)).isoformat(),
            "daily_hours": 2.5,
        },
        timeout_seconds=30,
    )
    assert plan_res["is_error"] is False
    assert plan_res["payload"]["validation_passed"] is True

    # 4. Validate invalid argument handling in search_syllabus
    bad_search = invoke_mcp_tool(
        "search_syllabus",
        {"query": "", "method": "invalid"},
        timeout_seconds=30,
    )
    assert "error" in bad_search["payload"]

