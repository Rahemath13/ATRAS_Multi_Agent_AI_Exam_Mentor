---
title: ATRAS Multi-Agent AI Exam Mentor
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ATRAS Multi-Agent AI Exam Mentor

An explainable, modular multi-agent examination preparation platform built with **LangGraph**, **Hybrid RAG (FAISS + BM25 + RRF + Cross-Encoder Reranking)**, **Groq LLM**, **FastMCP**, **FastAPI**, **Streamlit**, **SQLite/SQLAlchemy**, **MLflow**, **Docker**, and **GitHub Actions CI**.

---

## Problem Statement

Students preparing for complex examinations need more than a generic chatbot:
- Answers must be **grounded in official syllabus PDFs** with verifiable document and page citations.
- Weak and strong subjects must be computed **deterministically** — never hallucinated by an LLM.
- Study plans must respect **hard constraints** (daily available hours and target examination date).
- Conversations must **persist across requests and restarts** with isolated student sessions.
- Capabilities must be exposed through reusable APIs and **MCP tools**.

## Key Features

- **5-Agent LangGraph Workflow**: Router → {RAG | Performance Analysis | Study Planner | General} → Response, with chained `Performance → Study Planner` routing for combined requests.
- **Hybrid RAG Pipeline**: PyMuPDF extraction → configurable chunking (`800/150`) → `all-MiniLM-L6-v2` embeddings → FAISS CPU + BM25 (`rank-bm25`) → Reciprocal Rank Fusion (RRF) → Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Source-Grounded Refusal**: Exact `[filename, p. page]` citations and explicit refusal when retrieved context falls below threshold.
- **Deterministic Performance Analytics**: Configurable percentage thresholds (`<50%`, `50–69%`, `70–84%`, `≥85%`), weak-topic detection, and recommendations.
- **Validated Automated Study Planner**: Priority-weighted schedule including study, practice, and revision sessions, strictly validated against daily hours and exam date, saved in SQLite.
- **Standalone FastMCP STDIO Server**: Exposes `search_syllabus`, `get_student_performance`, `analyze_student_performance`, and `generate_study_plan` with argument validation and client discovery/invocation.
- **Persistent Session Memory**: SQLite-backed LangGraph `SqliteSaver` checkpointer keyed by `session_id` with student-session ownership enforcement.
- **MLflow Tracking**: Logs retrieval/reranking/total latency, parameters, and evaluation metrics to experiment `ATRAS-Exam-Mentor`.

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language & Package Mgmt | Python 3.11, `uv` (`uv.lock`) |
| Multi-Agent Orchestration | LangGraph (`StateGraph` + `SqliteSaver`) |
| LLM Provider | Groq API (`langchain-groq`, default `llama-3.3-70b-versatile`) |
| RAG & Retrieval | PyMuPDF, `RecursiveCharacterTextSplitter`, `sentence-transformers`, `faiss-cpu`, `rank-bm25`, Cross-Encoder |
| Backend & Database | FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2, SQLite |
| MCP Integration | FastMCP (standalone STDIO server + `mcp` client) |
| Frontend | Streamlit + `requests` |
| MLOps & Testing | MLflow, `pytest`, FastAPI `TestClient`, GitHub Actions |
| Deployment | Docker (`python:3.11-slim`), Docker Compose |

## Architecture Overview

See [`docs/architecture.md`](docs/architecture.md) for full diagrams and data flows.

```text
Streamlit Dashboard ──HTTP──► FastAPI Backend ──► LangGraph StateGraph (SqliteSaver)
                                                       │
                    ┌──────────────┬───────────────┬───┴──────────────┐
                    ▼              ▼               ▼                  ▼
                RAG Agent   Performance Agent  Study Planner   MCP Client ◄─STDIO─► FastMCP Server
                    │              │               │
                    ▼              └───────┬───────┘
        FAISS + BM25 + RRF + Rerank        ▼
                    │               SQLite + SQLAlchemy
                    └──────► MLflow Tracking (ATRAS-Exam-Mentor)
```

## Project Structure

```text
atras-multi-agent-ai-exam-mentor/
├── app/
│   ├── main.py                # FastAPI app entrypoint & lifespan
│   ├── config.py              # Pydantic Settings (.env)
│   ├── llm.py                 # Shared ChatGroq client factory
│   ├── logging_config.py      # Safe stderr/stdout logging w/ redaction
│   ├── agents/                # router, rag, performance, study_planner, response
│   ├── graph/                 # state.py, nodes.py, workflow.py
│   ├── rag/                   # pdf_loader, chunking, embeddings, vector_store, hybrid_search, reranker
│   ├── tools/                 # app_tools.py + mcp_client.py
│   ├── memory/                # checkpointer.py (SqliteSaver)
│   ├── database/              # models.py, session.py, repository.py
│   ├── services/              # rag_service, performance_service, study_plan_service, mlflow_service
│   └── api/                   # routes.py, schemas.py
├── mcp_server/server.py       # Standalone FastMCP STDIO server
├── frontend/streamlit_app.py  # 5-tab Streamlit dashboard
├── data/syllabus/             # Place official syllabus PDFs here
├── artifacts/faiss_index/     # Persisted FAISS index + chunk metadata
├── evaluation/                # dataset.json + run_evaluation.py
├── tests/                     # Unit, API, agent, memory & MCP pytest suites
├── docs/                      # architecture.md, security.md, evaluation_report.md
├── .github/workflows/ci.yml
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

## Local Setup

### 1. Install Dependencies (`uv`)
```bash
uv sync --python 3.11
```

### 2. Configure Environment
Copy `.env.example` to `.env` and add your Groq API key:
```bash
cp .env.example .env
```
Update `GROQ_API_KEY=<your-key>` (never commit `.env`).

### 3. Add Official Syllabus PDFs
Place your official syllabus PDF file(s) inside `data/syllabus/`, or upload them through the Streamlit **Syllabus Management** tab or `POST /upload-syllabus`.

### 4. Start the FastAPI Backend
```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Swagger UI is available at `http://localhost:8000/docs`.

### 5. Start the Streamlit Frontend
In a separate terminal:
```bash
uv run streamlit run frontend/streamlit_app.py
```
Dashboard opens at `http://localhost:8501`.

### 6. Run the Standalone MCP Server (STDIO)
The MCP client in `app/tools/mcp_client.py` automatically launches `mcp_server/server.py` over STDIO when discovering or invoking tools. You can also run it directly to inspect:
```bash
uv run python mcp_server/server.py
```
To test live discovery via FastAPI:
```bash
curl http://localhost:8000/mcp/tools
```

### 7. Start MLflow UI
```bash
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --port 5000
```
Open `http://localhost:5000` and select experiment **`ATRAS-Exam-Mentor`**.

### 8. Run RAG Evaluation
Once syllabus PDFs are indexed and `evaluation/dataset.json` is verified against your official PDFs:
```bash
uv run python evaluation/run_evaluation.py
```

## Docker Deployment

```bash
docker compose up --build
```
- FastAPI Backend: `http://localhost:8000` (Swagger UI: `/docs`)
- Streamlit Frontend: `http://localhost:8501`
- Persisted volumes: `./data/syllabus` and `./artifacts` (FAISS index, SQLite DB, checkpoints, MLflow DB).
- Note: For STDIO MCP, `mcp_server/server.py` is bundled inside the container image and launched on demand by the API container's MCP client.

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | System & component readiness status |
| `POST` | `/chat` | Multi-agent chat with session memory |
| `POST` | `/upload-syllabus` | Validate, ingest & rebuild FAISS/BM25 index |
| `GET` | `/syllabus` | List indexed syllabus PDFs |
| `POST` | `/performance/analyze` | Deterministic marks analysis & DB storage |
| `POST` | `/study-plan/generate` | Validated study schedule & DB storage |
| `GET` | `/sessions/{session_id}` | Retrieve session history (supports `student_id` ownership check) |
| `GET` | `/mcp/tools` | Live FastMCP STDIO tool discovery |

## Automated Testing

```bash
uv run pytest -v --tb=short
```
All unit, RAG, agent, memory, and API tests mock external LLM calls and use deterministic local embeddings/rerankers so CI runs without API keys or model downloads.

## Live Technical Demonstration Checklist

1. Start FastAPI (`uvicorn app.main:app --port 8000`) and Streamlit (`streamlit run frontend/streamlit_app.py`).
2. Open `http://localhost:8000/docs` to show Swagger UI and `/health`.
3. Upload an official syllabus PDF in **Syllabus Management**.
4. Ask a syllabus question in **AI Mentor** and inspect retrieved passages, scores, and `[filename, p. page]` citations.
5. Ask a follow-up question (e.g., *"Give me an example of it"*) to prove persistent session memory.
6. Enter student marks in **Performance Analysis** (`Python 85, Statistics 45, ML 60, Deep Learning 40`).
7. Generate a validated schedule in **Study Planner**.
8. Click **Discover MCP Tools** in **Conversation History** (or `GET /mcp/tools`) to demonstrate live FastMCP STDIO discovery.
9. Open MLflow UI (`http://localhost:5000`) to show experiment `ATRAS-Exam-Mentor`.
10. Run `uv run pytest -v` and show `.github/workflows/ci.yml` + `docker-compose.yml`.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — Architecture, agent responsibilities, RAG & MCP flows
- [`docs/security.md`](docs/security.md) — Threats, implemented controls, privacy, future hardening
- [`docs/evaluation_report.md`](docs/evaluation_report.md) — Evaluation methodology, real test results, limitations

