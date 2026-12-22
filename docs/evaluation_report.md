# Evaluation & Test Report — ATRAS Multi-Agent AI Exam Mentor

## 1. Test Environment

- **OS**: Windows (local development) / Ubuntu Latest (GitHub Actions CI)
- **Python**: `3.11.13` managed via `uv 0.8.4` (`uv.lock`)
- **Key Installed Versions**:
  - `langgraph==1.3.5`, `langgraph-checkpoint-sqlite==3.2.0`
  - `langchain-core==1.9.6`, `langchain-groq==1.2.1`
  - `pymupdf==2.3`, `faiss-cpu==1.16.1`, `sentence-transformers==6.3.0`, `rank-bm25==0.2.2`
  - `fastmcp==4.2.11`, `mcp==2.4.0`
  - `fastapi==0.168.4`, `sqlalchemy==2.1.10`, `streamlit==1.69.0`, `mlflow==3.19.0`, `pytest==9.2.0`

## 2. Automated Test Suite Results (Actual Verified Run)

Command executed:
```bash
uv run pytest -v --tb=short
```

Result: **`22 passed in 42.62s`** (exit code `0`)

| Test Suite | Tests | Result | Coverage |
| --- | --- | --- | --- |
| `tests/test_agents_and_memory.py` | 3 | PASSED | Intent routing (all 4 + combined), `Performance → Study Planner` trace (live MCP-enabled path), persistent SQLite checkpointer across simulated restart, follow-up rewrite, session isolation |
| `tests/test_api.py` | 4 | PASSED | `/health`, `/upload-syllabus` (+ invalid file 400), `/syllabus`, `/performance/analyze`, `/study-plan/generate`, `/chat`, `/sessions/{id}` (+ 403 ownership isolation) |
| `tests/test_mcp.py` | 2 | PASSED | Real FastMCP STDIO server tool discovery & invocations (`analyze_student_performance`, `get_student_performance`, `generate_study_plan`, `search_syllabus` arg validation) |
| `tests/test_performance_and_study_plan.py` | 4 | PASSED | Deterministic math, custom thresholds, weak topics, range validation, study-plan daily hour cap & exam-date bounds, SQLite persistence |
| `tests/test_rag.py` | 6 | PASSED | PyMuPDF extraction/metadata, PDF upload security validation, chunking & topic extraction, FAISS save/load/search, BM25 + RRF hybrid search + reranking, citations & unsupported-question refusal |
| `tests/test_tools_integration.py` | 3 | PASSED | All 5 LangChain tools registered, agents invoke tools with direct-service fallback (`via_mcp=False`), and tools route through MCP (`via_mcp=True`) when `ENABLE_MCP=true` |

## 3. Official Syllabus Corpus & Index

Three official JNTUH R-25 B.Tech. CSE PDFs placed in `data/syllabus/` were ingested, chunked (`chunk_size=800`, `chunk_overlap=150`), embedded with **`all-MiniLM-L6-v2` (dim `384`)**, persisted to `artifacts/faiss_index/`, synced with BM25, and registered in `artifacts/atras.db`:

| Filename | Subject Label | Pages |
| --- | --- | :---: |
| `R25B.Tech.AcademicRegulationsV2.pdf` | JNTUH R25 Academic Regulations | 17 |
| `R25B.TECH.CSECourseStructure.pdf` | JNTUH R25 CSE Course Structure | 4 |
| `R25B.Tech.CSEIIIYearSyllabusV2.pdf` | JNTUH R25 CSE Syllabus | 70 |
| **Total** | **3 official PDFs** | **91 non-empty pages → 355 chunks** |

## 4. Retrieval Evaluation Dataset & Methodology

Dataset: [`evaluation/dataset.json`](../evaluation/dataset.json) (manually verified against extracted page text and exact page numbers):
- **10 answerable questions** (`q1–q10`) spanning all 3 official PDFs (credit criteria, 10-point grading, MOOCs scaling, CGPA/SGPA, credit allocation, Operating Systems `CS402PC`, Computer Networks `CS404PC`, Machine Learning `CS405PC`, CRC/Hamming code, II Year II Sem course structure).
- **2 unanswerable out-of-scope questions** (`q11–q12`: baking recipe, FIFA Club World Cup score).
- **Parameters**: `chunk_size=800`, `chunk_overlap=150`, `retrieval_top_k=12`, `rerank_top_k=4`, `min_rerank_score=-2.0`, `embedding_model=all-MiniLM-L6-v2`, `reranker_model=cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **MLflow Experiment**: `ATRAS-Exam-Mentor` (`sqlite:///artifacts/mlflow.db`).

## 5. Comparative Retrieval Results (Actual Measured Runs)

| Method | Precision@4 | Recall@4 | MRR | Grounded Hit Rate | Unanswerable Refusal | Avg Retrieval (ms) | Avg Rerank (ms) | Avg Total (ms) | MLflow Run ID |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `semantic` (FAISS only) | 0.325 | 0.95 | 0.850 | 1.00 | 1.00* | 1019.12† | 0.00 | 1019.16† | `fd8fb232b7c6483e97f2e44b1db186b3` |
| `bm25` (keyword only) | 0.350 | 0.85 | 0.850 | 0.90 | 1.00* | 1.56 | 0.00 | 1.59 | `8f2d4fffa52c49fba89bc9481619238f` |
| `hybrid_rrf` (no rerank) | 0.350 | 0.95 | 0.925 | 1.00 | 1.00* | 12.99 | 0.00 | 13.02 | `acbafdb1c0c341a1a5bb03684536de2a` |
| **`hybrid_rrf` + Cross-Encoder** (initial) | 0.350 | 0.95 | **1.000** | **1.00** | **1.00** | 18.07 | 1619.17† | 1637.31† | `80d50d6d37c145d08d960f46bdf869b9` |
| **`hybrid_rrf` + Cross-Encoder** (final regex) | **0.350** | **0.95** | **1.000** | **1.00** | **1.00** | **18.55** | **764.76** | **783.38** | `125140fcc1e8437cabac9c40e5eed0c4` |

*\*Note: For un-reranked runs, `evaluation/run_evaluation.py` conservatively checks `rerank_score` (defaulting absent rerank scores to `-999.0`), so true score-gated refusal is properly measured by the Cross-Encoder runs where `q11` scored **`-11.0033`** and `q12` scored **`-10.7406`** (well below `min_rerank_score = -2.0`).*  
*†Note: The initial `semantic` and `hybrid_rrf + reranker` runs included one-time cold-start model loading on Q1; in the final cached run, avg total latency was `783.38 ms`.*

### Per-Question Top-1 Retrieval Verification (Final Run)

| ID | Top-1 Source | Page | Extracted Topic | Cross-Encoder Score | RR |
| --- | --- | :---: | --- | :---: | :---: |
| `q1` | `R25B.Tech.AcademicRegulationsV2.pdf` | 5 | `8.0 Criteria for Earning of Credits in a Course` | `6.0382` | 1.0 |
| `q2` | `R25B.Tech.AcademicRegulationsV2.pdf` | 9 | `10.0 Grading Procedure` | `8.4011` | 1.0 |
| `q3` | `R25B.Tech.AcademicRegulationsV2.pdf` | 4 | `5.13 Additional learning resources` | `6.0064` | 1.0 |
| `q4` | `R25B.Tech.AcademicRegulationsV2.pdf` | 10 | `11.0 Declaration of Results and issue of Grade Memo` | `5.0287` | 1.0 |
| `q5` | `R25B.Tech.AcademicRegulationsV2.pdf` | 2 | `3.2.3 Subject Course Classification` | `7.3741` | 1.0 |
| `q6` | `R25B.Tech.CSEIIIYearSyllabusV2.pdf` | 57 | `CS402PC: OPERATING SYSTEMS` | `8.6051` | 1.0 |
| `q7` | `R25B.Tech.CSEIIIYearSyllabusV2.pdf` | 61 | `CS404PC: COMPUTER NETWORKS` | `4.4310` | 1.0 |
| `q8` | `R25B.Tech.CSEIIIYearSyllabusV2.pdf` | 63 | `CS405PC: MACHINE LEARNING` | `7.2078` | 1.0 |
| `q9` | `R25B.Tech.CSEIIIYearSyllabusV2.pdf` | 62 | `UNIT - V` | `6.5718` | 1.0 |
| `q10` | `R25B.TECH.CSECourseStructure.pdf` | 2 | `None` | `6.6860` | 1.0 |
| `q11` | *(Refused — out of scope)* | — | — | `-11.0033` (max) | — |
| `q12` | *(Refused — out of scope)* | — | — | `-10.7406` (max) | — |

### Live FastMCP STDIO Verification on Official PDFs
- Tool invoked: `search_syllabus(query="minimum marks required in SEE and CIE combined to earn credits", top_k=3)`
- Result: `is_error=False`, `indexed=True`, Top-1 citation: **`R25B.Tech.AcademicRegulationsV2.pdf` p. 5** (`8.0 Criteria for Earning of Credits in a Course`, score `6.6611`).

## 6. Issues Found & Fixed During Testing

1. **Python 3.11 f-string syntax (`app/agents/rag_agent.py`)**: Extracted conditional history prefix outside f-string expression to avoid backslash-in-f-string error.
2. **PyMuPDF 2.3 deprecation warning (`app/rag/pdf_loader.py`)**: Replaced `import fitz` with `import pymupdf`.
3. **Small-corpus BM25 zero-IDF collapse (`app/rag/hybrid_search.py`)**: Switched to `BM25Plus` for corpora with `≤ 4` chunks and required ≥1 query token overlap.
4. **Noisy topic heading extraction (`app/rag/chunking.py`)**: Tightened `_HEADING_RE` so textbook publication years (e.g., `2008 PHI Learning Pvt. Ltd`) and grade-table digits (e.g., `5 Below 40`) are ignored in favor of real course codes (`CS402PC: OPERATING SYSTEMS`), `UNIT - V`, and numbered sections (`8.0 Criteria...`, `10.0 Grading Procedure`).

## 7. Key Takeaways, Limitations & Future Improvements

- **Key experimental finding**: On the 10 verified JNTUH R-25 questions, `hybrid_rrf` improved `MRR` from `0.850` (FAISS or BM25 alone) to `0.925`, and adding the Cross-Encoder reranker pushed **`MRR` to `1.000`** with a ~15-point logit gap separating syllabus questions (`+4.43` to `+8.61`) from out-of-scope queries (`-11.00` to `-10.74`).
- **Why `Precision@4` is `0.35`**: Nine of ten answerable questions map to a single exact page, so returning 4 chunks naturally includes 1–3 adjacent/related pages (e.g. lab manuals or regulation cross-references) alongside the primary page.
- **Live Groq + RAG run (MLflow)**: Logged run `bbfcc42a3e2e4567b342bf1789a1efbe` (`rag_agent_query`, `retrieval_latency_ms=14930.1` cold start, `reranking_latency_ms=2632.0`, `total_response_latency_ms=17660.39`, `retrieved_chunks=4.0`). Warm end-to-end latency will be substantially lower after initial model load.
- **Docker Compose verification**: `docker-compose.yml` passes YAML validation, **but Docker Desktop daemon is not running on this machine**, so `docker compose up --build` still needs to be executed after starting Docker Desktop.
- **GitHub Actions CI**: `.github/workflows/ci.yml` passes YAML validation, pending initial Git commit and push to GitHub.
- **Dataset size & future work**: Expand `evaluation/dataset.json` to 30–50 verified questions (including multi-page synthesis queries), compare chunk sizes (`500` vs `800` vs `1200`), and add LLM-as-a-judge citation-entailment scoring.
