"""LangGraph node implementations wiring specialised agents into the shared state."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.performance_agent import run_performance_agent
from app.agents.rag_agent import run_rag_agent
from app.agents.response_agent import build_final_response
from app.agents.router_agent import route_request
from app.agents.study_planner_agent import run_study_planner_agent
from app.graph.state import ATRASState
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

_GENERAL_SYSTEM_PROMPT = (
    "You are ATRAS, a helpful, concise AI examination mentor. "
    "Respond politely to greetings or general exam preparation strategy questions. "
    "Remind the student they can upload syllabus PDFs, ask syllabus questions, "
    "share exam marks for performance analysis, or request a study plan."
)


def _latest_user_text(state: ATRASState) -> str:
    if state.get("user_query"):
        return str(state["user_query"])
    for msg in reversed(state.get("messages", [])):
        if getattr(msg, "type", "") == "human":
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def make_nodes(llm=None, rag_service: RAGService | None = None, log_mlflow: bool = True):
    """Build node callables closing over optional shared LLM and RAGService."""

    def router_node(state: ATRASState) -> dict[str, Any]:
        query = _latest_user_text(state)
        decision = route_request(
            user_message=query,
            messages=state.get("messages", []),
            llm=llm,
        )
        trace = list(state.get("agent_trace", [])) + ["router_agent"]
        return {
            "user_query": query,
            "intent": decision.intent,
            "route_confidence": decision.confidence,
            "route_reasoning": decision.reasoning,
            "needs_study_plan": decision.needs_study_plan,
            "agent_trace": trace,
            # Reset turn-specific outputs while keeping persistent messages
            "rag_result": None,
            "performance_result": None,
            "study_plan_result": None,
            "general_answer": None,
            "citations": [],
            "retrieved_passages": [],
            "error": None,
        }

    def rag_node(state: ATRASState) -> dict[str, Any]:
        query = _latest_user_text(state)
        result = run_rag_agent(
            query=query,
            history=state.get("messages", []),
            llm=llm,
            rag_service=rag_service,
            log_mlflow=log_mlflow,
        )
        trace = list(state.get("agent_trace", [])) + ["rag_agent"]
        return {
            "rag_result": result,
            "citations": result.get("citations", []),
            "retrieved_passages": result.get("retrieved_passages", []),
            "agent_trace": trace,
        }

    def performance_node(state: ATRASState) -> dict[str, Any]:
        query = _latest_user_text(state)
        result = run_performance_agent(
            student_id=state.get("student_id", "student_001"),
            user_message=query,
            explicit_scores=state.get("scores"),
        )
        trace = list(state.get("agent_trace", [])) + ["performance_agent"]
        return {
            "performance_result": result,
            "agent_trace": trace,
        }

    def study_planner_node(state: ATRASState) -> dict[str, Any]:
        query = _latest_user_text(state)
        raw_exam_date = state.get("exam_date")
        parsed_exam_date = date.fromisoformat(raw_exam_date) if raw_exam_date else None
        result = run_study_planner_agent(
            student_id=state.get("student_id", "student_001"),
            user_message=query,
            performance_result=state.get("performance_result"),
            daily_hours=state.get("daily_hours"),
            exam_date=parsed_exam_date,
        )
        trace = list(state.get("agent_trace", [])) + ["study_planner_agent"]
        return {
            "study_plan_result": result,
            "agent_trace": trace,
        }

    def general_node(state: ATRASState) -> dict[str, Any]:
        query = _latest_user_text(state)
        if llm is not None:
            try:
                resp = llm.invoke(
                    [
                        SystemMessage(content=_GENERAL_SYSTEM_PROMPT),
                        HumanMessage(content=query),
                    ]
                )
                answer = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
            except Exception as exc:
                logger.warning("General query LLM call failed: %s", exc)
                answer = (
                    "Hello! I am ATRAS, your Multi-Agent AI Exam Mentor. "
                    "You can ask syllabus questions, share marks for performance analysis, "
                    "or ask for a personalized study plan."
                )
        else:
            answer = (
                "Hello! I am ATRAS, your Multi-Agent AI Exam Mentor. "
                "I can help you: (1) search and explain official syllabus PDFs with citations, "
                "(2) analyze your examination marks deterministically, and "
                "(3) generate a validated daily study plan."
            )
        trace = list(state.get("agent_trace", [])) + ["general_handler"]
        return {
            "general_answer": answer,
            "agent_trace": trace,
        }

    def response_node(state: ATRASState) -> dict[str, Any]:
        final_text, citations = build_final_response(
            intent=state.get("intent", "GENERAL_QUERY"),
            rag_result=state.get("rag_result"),
            performance_result=state.get("performance_result"),
            study_plan_result=state.get("study_plan_result"),
            general_answer=state.get("general_answer"),
            error=state.get("error"),
        )
        trace = list(state.get("agent_trace", [])) + ["response_agent"]
        return {
            "final_response": final_text,
            "citations": citations,
            "messages": [AIMessage(content=final_text)],
            "agent_trace": trace,
        }

    return {
        "router_agent": router_node,
        "rag_agent": rag_node,
        "performance_agent": performance_node,
        "study_planner_agent": study_planner_node,
        "general_handler": general_node,
        "response_agent": response_node,
    }

