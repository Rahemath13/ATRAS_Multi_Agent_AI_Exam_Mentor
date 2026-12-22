"""Streamlit student dashboard communicating strictly with the ATRAS FastAPI backend."""

from __future__ import annotations

import os
import sys
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend import embedded_engine

load_dotenv()


def _resolve_api_base_url() -> str:
    """Resolve backend URL from environment/.env, Streamlit secrets, or localhost."""
    for key in ("API_BASE_URL", "BACKEND_URL"):
        env_url = os.getenv(key, "").strip()
        if env_url:
            return env_url.rstrip("/")
    try:
        for key in ("API_BASE_URL", "BACKEND_URL"):
            secret_url = str(st.secrets.get(key, "")).strip()
            if secret_url:
                return secret_url.rstrip("/")
    except Exception:
        # No secrets.toml configured locally
        pass
    return "http://localhost:8000"


API_BASE_URL = _resolve_api_base_url()
REQUEST_TIMEOUT = 90
_HTTP_SESSION = requests.Session()


def _clean_error(status_code: int, raw_text: str) -> str:
    stripped = (raw_text or "").strip()
    if stripped.startswith("<!DOCTYPE") or stripped.startswith("<html"):
        return f"HTTP {status_code}: Backend service is unavailable or restarting."
    return f"HTTP {status_code}: {stripped[:240]}"


def _api_get(path: str, params: dict[str, Any] | None = None) -> tuple[bool, Any]:
    try:
        resp = _HTTP_SESSION.get(f"{API_BASE_URL}{path}", params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = _clean_error(resp.status_code, resp.text)
            return False, detail
        return True, resp.json()
    except Exception as exc:
        return False, f"Backend unreachable ({API_BASE_URL}): {exc}"


def _api_post(
    path: str,
    json_payload: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
) -> tuple[bool, Any]:
    try:
        resp = _HTTP_SESSION.post(
            f"{API_BASE_URL}{path}",
            json=json_payload,
            files=files,
            data=data,
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = _clean_error(resp.status_code, resp.text)
            return False, detail
        return True, resp.json()
    except Exception as exc:
        return False, f"Backend unreachable ({API_BASE_URL}): {exc}"


def _init_session_state() -> None:
    st.session_state.setdefault("student_id", "student_001")
    st.session_state.setdefault("session_id", f"sess_{uuid.uuid4().hex[:10]}")
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("last_performance", None)
    st.session_state.setdefault("last_study_plan", None)


st.set_page_config(
    page_title="ATRAS Multi-Agent AI Exam Mentor",
    page_icon="🎓",
    layout="wide",
)
_init_session_state()

# Sidebar: identity & system status
with st.sidebar:
    st.title("ATRAS Mentor")
    st.caption("Multi-Agent AI Exam Mentor")
    st.session_state["student_id"] = st.text_input(
        "Student ID", value=st.session_state["student_id"]
    ).strip() or "student_001"
    st.session_state["session_id"] = st.text_input(
        "Session ID", value=st.session_state["session_id"]
    ).strip() or f"sess_{uuid.uuid4().hex[:10]}"

    if st.button("New Session", width="stretch"):
        st.session_state["session_id"] = f"sess_{uuid.uuid4().hex[:10]}"
        st.session_state["chat_messages"] = []
        st.rerun()

    st.divider()
    st.subheader("Backend Status")
    ok, health = _api_get("/health")
    use_embedded = not ok
    if ok:
        st.success("API Online (FastAPI)")
        st.write(f"- RAG Indexed: `{health['rag_indexed']}` ({health['indexed_chunks']} chunks)")
        st.write(f"- Groq LLM Ready: `{health['llm_configured']}`")
        st.write(f"- MCP Enabled: `{health['mcp_enabled']}`")
        st.write(f"- MLflow Enabled: `{health['mlflow_enabled']}`")
        st.caption(f"Backend: `{API_BASE_URL}`")
    else:
        health = embedded_engine.get_embedded_health()
        st.success("Live Mode (Embedded Engine)")
        st.write(f"- RAG Indexed: `{health['rag_indexed']}` ({health['indexed_chunks']} chunks)")
        st.write(f"- Groq LLM Ready: `{health['llm_configured']}`")
        st.caption("External FastAPI offline — running in-process on Streamlit Cloud.")

st.title("ATRAS Multi-Agent AI Exam Mentor")

if use_embedded:
    st.info(
        "**Live Demo Mode:** Running directly inside Streamlit Cloud using the "
        "3 pre-indexed official JNTUH R-25 PDFs (`355` chunks), BM25 retrieval, "
        "deterministic performance analytics, and validated study planner "
        "(full FastAPI + FAISS + Cross-Encoder + FastMCP + MLflow stack runs locally via "
        "`docker compose up --build`)."
    )

tab_mentor, tab_syllabus, tab_perf, tab_plan, tab_history = st.tabs(
    [
        "1. AI Mentor",
        "2. Syllabus Management",
        "3. Performance Analysis",
        "4. Study Planner",
        "5. Conversation History",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: AI Mentor
# ---------------------------------------------------------------------------
with tab_mentor:
    st.subheader("Chat with the Multi-Agent Mentor")
    st.caption(
        f"Student: `{st.session_state['student_id']}` | Session: `{st.session_state['session_id']}`"
    )

    for entry in st.session_state["chat_messages"]:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            meta = entry.get("meta")
            if meta:
                with st.expander("Agent Trace, Citations & Passages"):
                    st.write(f"**Intent:** `{meta.get('intent')}`")
                    st.write(f"**Trace:** `{' → '.join(meta.get('agent_trace', []))}`")
                    st.write(f"**Latency:** `{meta.get('latency_ms', 0)} ms`")
                    if meta.get("citations"):
                        st.write("**Citations:**")
                        for c in meta["citations"]:
                            st.write(
                                f"- `{c['source_filename']}` (p. {c['page_number']}, "
                                f"score={c.get('score')})"
                            )
                    if meta.get("retrieved_passages"):
                        st.write("**Retrieved Passages:**")
                        for p in meta["retrieved_passages"]:
                            st.markdown(
                                f"> **{p['source_filename']} p.{p['page_number']}** "
                                f"(rerank={p.get('rerank_score')})\n>\n> {p['text']}"
                            )

    prompt = st.chat_input(
        "Ask about your syllabus, follow up on an earlier answer, or share your exam marks..."
    )
    if prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Coordinating agents..."):
                if use_embedded:
                    ok_chat = True
                    result = embedded_engine.run_embedded_chat(
                        student_id=st.session_state["student_id"],
                        session_id=st.session_state["session_id"],
                        message=prompt,
                        history=st.session_state["chat_messages"][:-1],
                        last_performance=st.session_state.get("last_performance"),
                    )
                else:
                    ok_chat, result = _api_post(
                        "/chat",
                        json_payload={
                            "student_id": st.session_state["student_id"],
                            "session_id": st.session_state["session_id"],
                            "message": prompt,
                        },
                    )
            if ok_chat:
                answer = result.get("answer", "")
                st.markdown(answer)
                meta = {
                    "intent": result.get("intent"),
                    "agent_trace": result.get("agent_trace", []),
                    "citations": result.get("citations", []),
                    "retrieved_passages": result.get("retrieved_passages", []),
                    "latency_ms": result.get("latency_ms", 0),
                }
                if result.get("performance_result"):
                    st.session_state["last_performance"] = result["performance_result"]
                if result.get("study_plan_result"):
                    st.session_state["last_study_plan"] = result["study_plan_result"]
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": answer, "meta": meta}
                )
                with st.expander("Agent Trace, Citations & Passages"):
                    st.write(f"**Intent:** `{meta['intent']}`")
                    st.write(f"**Trace:** `{' → '.join(meta['agent_trace'])}`")
                    st.write(f"**Latency:** `{meta['latency_ms']} ms`")
                    if meta["citations"]:
                        st.write("**Citations:**")
                        for c in meta["citations"]:
                            st.write(
                                f"- `{c['source_filename']}` (p. {c['page_number']}, "
                                f"score={c.get('score')})"
                            )
            else:
                err_msg = f"Error: {result}"
                st.error(err_msg)
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": err_msg}
                )

# ---------------------------------------------------------------------------
# Tab 2: Syllabus Management
# ---------------------------------------------------------------------------
with tab_syllabus:
    st.subheader("Upload Official Syllabus PDF")
    subject_input = st.text_input("Subject Label (optional)", placeholder="e.g., Machine Learning")
    uploaded_file = st.file_uploader("Choose a syllabus PDF", type=["pdf"])
    if st.button("Ingest & Rebuild Index", disabled=uploaded_file is None):
        if uploaded_file is not None:
            with st.spinner("Extracting PDF, chunking, embedding, and rebuilding FAISS/BM25..."):
                ok, res = _api_post(
                    "/upload-syllabus",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    },
                    data={"subject": subject_input} if subject_input.strip() else None,
                )
            if ok:
                st.success(
                    f"Indexed `{res['stored_filename']}` "
                    f"({res['page_count']} pages, {res['document_chunks']} chunks)."
                )
                st.json(res)
            else:
                st.error(f"Upload failed: {res}")

    st.divider()
    st.subheader("Indexed Syllabus Documents")
    if use_embedded:
        ok_docs, docs_payload = True, embedded_engine.list_embedded_syllabus()
    else:
        ok_docs, docs_payload = _api_get("/syllabus")
    if ok_docs:
        st.write(
            f"**Index Ready:** `{docs_payload['indexed']}` | "
            f"**Total Chunks:** `{docs_payload['total_chunks']}`"
        )
        if docs_payload["documents"]:
            st.dataframe(docs_payload["documents"], width="stretch")
        else:
            st.info("No syllabus PDFs uploaded yet.")
    else:
        st.warning(str(docs_payload))

# ---------------------------------------------------------------------------
# Tab 3: Performance Analysis
# ---------------------------------------------------------------------------
with tab_perf:
    st.subheader("Deterministic Performance Analysis")
    st.caption("Demo sample defaults are synthetic; adjust marks for any student.")

    col1, col2 = st.columns(2)
    with col1:
        py_score = st.number_input("Python", min_value=0.0, max_value=100.0, value=85.0)
        stats_score = st.number_input("Statistics", min_value=0.0, max_value=100.0, value=45.0)
    with col2:
        ml_score = st.number_input("Machine Learning", min_value=0.0, max_value=100.0, value=60.0)
        dl_score = st.number_input("Deep Learning", min_value=0.0, max_value=100.0, value=40.0)

    extra_subject = st.text_input("Optional Extra Subject", placeholder="e.g., Linear Algebra")
    extra_score = st.number_input("Extra Subject Score", min_value=0.0, max_value=100.0, value=0.0)

    if st.button("Analyze Performance", type="primary"):
        scores = {
            "Python": py_score,
            "Statistics": stats_score,
            "Machine Learning": ml_score,
            "Deep Learning": dl_score,
        }
        if extra_subject.strip():
            scores[extra_subject.strip()] = extra_score

        if use_embedded:
            ok_perf = True
            res = embedded_engine.run_embedded_performance(
                student_id=st.session_state["student_id"],
                scores=scores,
                max_score=100.0,
            )
        else:
            ok_perf, res = _api_post(
                "/performance/analyze",
                json_payload={
                    "student_id": st.session_state["student_id"],
                    "scores": scores,
                    "max_score": 100.0,
                },
            )
        if ok_perf:
            st.session_state["last_performance"] = res
            st.success("Performance analysis completed.")
        else:
            st.error(f"Analysis failed: {res}")

    perf = st.session_state.get("last_performance")
    if perf and "error" not in perf:
        m1, m2, m3 = st.columns(3)
        m1.metric("Average %", f"{perf.get('average_percentage', 0):.1f}%")
        m2.metric("Weak Subjects", len(perf.get("weak_subjects", [])))
        m3.metric("Strong Subjects", len(perf.get("strong_subjects", [])))

        breakdown = perf.get("subject_breakdown", {})
        if breakdown:
            rows = [
                {
                    "Subject": subj,
                    "Score": info["score"],
                    "Percentage": info["percentage"],
                    "Classification": info["classification"],
                }
                for subj, info in breakdown.items()
            ]
            st.dataframe(rows, width="stretch")
            st.bar_chart({r["Subject"]: r["Percentage"] for r in rows})

        st.write("**Weak Subjects:**", ", ".join(perf.get("weak_subjects", [])) or "None")
        st.write("**Strong Subjects:**", ", ".join(perf.get("strong_subjects", [])) or "None")
        st.write("**Recommendations:**")
        for rec in perf.get("recommendations", []):
            st.write(f"- {rec}")

# ---------------------------------------------------------------------------
# Tab 4: Study Planner
# ---------------------------------------------------------------------------
with tab_plan:
    st.subheader("Automated Study Plan Generator")
    exam_date = st.date_input(
        "Target Examination Date",
        value=date.today() + timedelta(days=7),
        min_value=date.today(),
    )
    daily_hours = st.slider("Available Daily Study Hours", min_value=0.5, max_value=12.0, value=3.0, step=0.5)
    weak_default = ""
    if st.session_state.get("last_performance"):
        weak_default = ", ".join(st.session_state["last_performance"].get("weak_subjects", []))
    weak_text = st.text_input(
        "Weak Subjects (comma-separated, leave blank to use latest DB analysis)",
        value=weak_default,
        placeholder="Statistics, Deep Learning",
    )

    if st.button("Generate Study Plan", type="primary"):
        weak_list = [s.strip() for s in weak_text.split(",") if s.strip()] or None
        if use_embedded:
            ok_plan = True
            last_perf = st.session_state.get("last_performance") or {}
            breakdown = last_perf.get("subject_breakdown") or {}
            plan = embedded_engine.run_embedded_study_plan(
                student_id=st.session_state["student_id"],
                exam_date=exam_date,
                daily_hours=float(daily_hours),
                weak_subjects=weak_list or last_perf.get("weak_subjects") or None,
                all_subjects=list(breakdown.keys()) or None,
                subject_percentages={s: float(v["percentage"]) for s, v in breakdown.items()} or None,
            )
        else:
            ok_plan, plan = _api_post(
                "/study-plan/generate",
                json_payload={
                    "student_id": st.session_state["student_id"],
                    "exam_date": exam_date.isoformat(),
                    "daily_hours": float(daily_hours),
                    "weak_subjects": weak_list,
                },
            )
        if ok_plan:
            st.session_state["last_study_plan"] = plan
            st.success(f"Validated study plan generated ({plan['total_days']} days, {plan['total_hours']}h total).")
        else:
            st.error(f"Study plan generation failed: {plan}")

    plan = st.session_state.get("last_study_plan")
    if plan and "error" not in plan:
        p1, p2, p3 = st.columns(3)
        p1.metric("Total Days", plan.get("total_days", 0))
        p2.metric("Daily Limit", f"{plan.get('daily_hours', 0)} h")
        p3.metric("Validation Passed", str(plan.get("validation_passed", False)))

        flat_rows = []
        for day in plan.get("schedule", []):
            for s in day.get("sessions", []):
                flat_rows.append(
                    {
                        "Day": day["day"],
                        "Date": day["date"],
                        "Subject": s["subject"],
                        "Topic": s["topic"],
                        "Type": s["session_type"],
                        "Priority": s["priority"],
                        "Hours": s["duration_hours"],
                    }
                )
        if flat_rows:
            st.dataframe(flat_rows, width="stretch")

# ---------------------------------------------------------------------------
# Tab 5: Conversation History
# ---------------------------------------------------------------------------
with tab_history:
    st.subheader("Persistent Session History")
    lookup_session = st.text_input(
        "Session ID to inspect",
        value=st.session_state["session_id"],
        key="history_lookup_id",
    )
    if st.button("Load Session History"):
        if use_embedded:
            ok_hist = True
            hist = {
                "student_id": st.session_state["student_id"],
                "message_count": len(st.session_state["chat_messages"]),
                "last_intent": (
                    st.session_state["chat_messages"][-1].get("meta", {}).get("intent")
                    if st.session_state["chat_messages"]
                    else None
                ),
                "messages": st.session_state["chat_messages"],
            }
        else:
            ok_hist, hist = _api_get(
                f"/sessions/{lookup_session}",
                params={"student_id": st.session_state["student_id"]},
            )
        if ok_hist:
            st.write(
                f"**Student:** `{hist.get('student_id')}` | "
                f"**Messages:** `{hist.get('message_count')}` | "
                f"**Last Intent:** `{hist.get('last_intent')}`"
            )
            for msg in hist.get("messages", []):
                with st.chat_message(msg.get("role", "assistant")):
                    st.markdown(msg.get("content", ""))
        else:
            st.warning(str(hist))

    st.divider()
    st.subheader("MCP Server Tool Discovery")
    if st.button("Discover MCP Tools"):
        if use_embedded:
            ok_mcp, mcp_info = True, embedded_engine.get_embedded_mcp_tools()
        else:
            ok_mcp, mcp_info = _api_get("/mcp/tools")
        if ok_mcp and mcp_info.get("connected"):
            if mcp_info.get("mode") == "embedded_catalog":
                st.success(
                    f"FastMCP tool catalog loaded ({mcp_info['tool_count']} tools defined in mcp_server/server.py)."
                )
                st.caption("Connect to local FastAPI (`uv run uvicorn app.main:app`) for live STDIO invocation.")
            else:
                st.success(f"Connected to FastMCP server ({mcp_info['tool_count']} tools discovered).")
            st.json(mcp_info["tools"])
        else:
            st.error(f"MCP discovery issue: {mcp_info}")

