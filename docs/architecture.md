# System Architecture — ATRAS Multi-Agent AI Exam Mentor

## 1. High-Level Architecture

```mermaid
flowchart TB
    User["Student / Demo User"] --> UI["Streamlit Dashboard<br/>(frontend/streamlit_app.py)"]
    UI -->|REST JSON / Multipart PDF| API["FastAPI Backend<br/>(app/main.py, app/api/routes.py)"]

    API --> WM["ATRASWorkflowManager<br/>(LangGraph StateGraph)"]
    WM --> CKPT[("SQLite Checkpointer<br/>(artifacts/checkpoints.db)")]

    subgraph Agents["LangGraph Multi-Agent Workflow"]
        R["Router Agent"]
        RAG["RAG Agent"]
        PA["Performance Agent"]
        SP["Study Planner Agent"]
        GEN["General Handler"]
        RESP["Response Agent"]
        R -->|RAG_QUERY| RAG
        R -->|PERFORMANCE_ANALYSIS| PA
        R -->|STUDY_PLAN| SP
        R -->|GENERAL_QUERY| GEN
        PA -->|needs_study_plan=true| SP
        PA -->|needs_study_plan=false| RESP
        RAG --> RESP
        SP --> RESP
        GEN --> RESP
    end

    WM --> R
    RAG --> RAGS["RAGService<br/>(Hybrid Search + Rerank)"]
    RAGS --> IDX[("FAISS Index + Metadata<br/>(artifacts/faiss_index/)")]
    RAGS --> BM25["BM25Okapi Index"]

    PA --> SVC["Shared Domain Services<br/>(performance_service / study_plan_service)"]
    SP --> SVC
    SVC --> DB[("SQLite + SQLAlchemy<br/>(artifacts/atras.db)")]

    API --> MCPC["MCP STDIO Client<br/>(app/tools/mcp_client.py)"]
    MCPC <-->|STDIO JSON-RPC| MCPS["FastMCP Server<br/>(mcp_server/server.py)"]
    MCPS --> SVC
    MCPS --> RAGS

    RAG --> MLF["MLflow Tracking<br/>(ATRAS-Exam-Mentor)"]
```

## 2. Agent Responsibilities

| Agent | File | Role | Deterministic vs LLM |
| --- | --- | --- | --- |
| **Router Agent** | `app/agents/router_agent.py` | Structured intent classification (`RAG_QUERY`, `PERFORMANCE_ANALYSIS`, `STUDY_PLAN`, `GENERAL_QUERY`) and combined `needs_study_plan` detection. | Groq structured output + deterministic heuristic fallback |
| **RAG Agent** | `app/agents/rag_agent.py` | Follow-up query rewriting, hybrid retrieval, cross-encoder reranking, grounding check, cited answer synthesis, refusal when insufficient context. | Hybrid retrieval + threshold check deterministic; rewrite & synthesis via Groq |
| **Performance Agent** | `app/agents/performance_agent.py` | Extracts marks from chat or explicit API payload, computes percentages/bands/weak topics/recommendations, persists to SQLite. | 100% deterministic Python |
| **Study Planner Agent** | `app/agents/study_planner_agent.py` | Extracts exam date & daily hours, pulls weak subjects/topics, builds & validates daily schedule, persists to SQLite. | 100% deterministic Python |
| **Response Agent** | `app/agents/response_agent.py` | Assembles final student-friendly markdown response, preserves deduplicated citations, returns consistent schema. | Deterministic formatting |

## 3. Hybrid RAG Pipeline

```mermaid
flowchart LR
    PDF["Official Syllabus PDF"] --> Loader["PyMuPDF Loader<br/>(validate, clean, page #)"]
    Loader --> Chunk["RecursiveCharacterTextSplitter<br/>(800 chars, 150 overlap)"]
    Chunk --> Emb["all-MiniLM-L6-v2<br/>(L2 normalized)"]
    Emb --> FAISS["FAISS IndexFlatIP"]
    Chunk --> BM25["BM25Okapi"]

    Q["Student Query<br/>(+ follow-up rewrite)"] --> QEmb["Query Embedding"]
    QEmb --> FAISS
    Q --> BM25
    FAISS -->|Top 12 semantic| RRF["Reciprocal Rank Fusion<br/>(k=60)"]
    BM25 -->|Top 12 keyword| RRF
    RRF -->|Top 12 candidates| CE["Cross-Encoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
    CE -->|Top 4 passages| Gate{"min_rerank_score<br/>threshold"}
    Gate -->|Pass| LLM["Groq LLM<br/>(grounded + citations)"]
    Gate -->|Fail| Refuse["Explicit Refusal"]
```

## 4. MCP Integration Flow

```mermaid
sequenceDiagram
    participant Client as FastAPI / Agent Tools
    participant MCPC as app/tools/mcp_client.py
    participant Server as mcp_server/server.py (FastMCP)
    participant Svc as Shared App Services

    Client->>MCPC: discover_mcp_tools() / invoke_mcp_tool(name, args)
    MCPC->>Server: Spawn STDIO subprocess & initialize()
    Server-->>MCPC: list_tools() metadata & schemas
    MCPC->>Server: call_tool(name, validated args)
    Server->>Svc: Reuse RAG / Performance / Study Plan services
    Svc-->>Server: Structured result dict
    Server-->>MCPC: JSON-RPC CallToolResult (logs strictly to stderr)
    MCPC-->>Client: Normalized Python payload
```

## 5. Data & Session Persistence

- **`artifacts/atras.db` (SQLAlchemy)**: `students`, `subject_scores`, `performance_analyses`, `study_plans`, `session_metadata`, `syllabus_documents`.
- **`artifacts/checkpoints.db` (LangGraph `SqliteSaver`)**: Thread-keyed conversation checkpoints enabling follow-up coreference across API restarts.
- **`artifacts/faiss_index/`**: `index.faiss`, `chunks.json`, and `manifest.json` (model fingerprint check prevents mismatched query/index embeddings).
- **`artifacts/mlflow.db`**: MLflow experiment `ATRAS-Exam-Mentor` tracking parameters, latencies, and evaluation IR metrics.

