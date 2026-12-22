# Security & Privacy Design — ATRAS Multi-Agent AI Exam Mentor

## 1. Threat Model

| Threat | Vector | Impact |
| --- | --- | --- |
| **API Key Exposure** | Hardcoded keys, logs, or committed `.env` | Unauthorized Groq billing/quota abuse |
| **Malicious File Upload** | Path traversal filenames, spoofed extensions, oversized PDFs | Disk exhaustion, arbitrary file write, parser crash |
| **Prompt Injection via PDFs** | Adversarial instructions embedded inside uploaded syllabus text | Hijacked answers, fabricated citations, instruction override |
| **Hallucinated Syllabus Claims** | Unbounded LLM generation without context checks | Misleading exam guidance & fake citations |
| **Cross-Student Data Access** | Supplying another student's `session_id` | Unauthorized access to private chat history/scores |
| **SQL Injection** | Unparameterized database queries | Data leakage or corruption |
| **MCP Abuse / Crash** | Unvalidated tool arguments or stdout log pollution | Subprocess hang, corrupt JSON-RPC, runtime exceptions |

## 2. Implemented Security Controls

1. **Secrets Management**: `GROQ_API_KEY` loaded strictly from environment / `.env` via Pydantic `BaseSettings` with `repr=False`. `.env` is ignored in `.gitignore` and `.dockerignore`.
2. **Log Redaction**: Custom `SecretRedactionFilter` in `app/logging_config.py` scrubs Groq tokens (`gsk_...`) and API key patterns from log lines.
3. **Upload Hardening** (`app/rag/pdf_loader.py` & `app/api/routes.py`):
   - Enforces `.pdf` extension check.
   - Enforces configurable byte size cap (`MAX_UPLOAD_SIZE_MB=20`).
   - Checks `%PDF-` magic header bytes.
   - Sanitizes server-side filenames via `sanitize_filename()` (strips path traversal and unsafe characters) and checks resolved path stays within `DATA_DIR`.
   - Computes SHA-256 checksum for traceability.
4. **Prompt Injection Mitigation**: Retrieved syllabus chunks are wrapped in `<syllabus_context>...</syllabus_context>` tags with an explicit system rule treating all PDF text strictly as untrusted reference data, never executable instructions.
5. **Grounded Response Gate**: Enforces `min_rerank_score` threshold; when insufficient evidence exists, returns an explicit refusal instead of hallucinating citations or page numbers.
6. **Student & Session Isolation**: `session_metadata` links every `session_id` to its owning `student_id`. Both `POST /chat` and `GET /sessions/{session_id}?student_id=...` raise `403 Forbidden` on ownership mismatch.
7. **SQL Injection Protection**: All persistence uses SQLAlchemy 2.0 ORM and parameterized statements; foreign keys are enforced in SQLite via `PRAGMA foreign_keys=ON`.
8. **Input & Domain Validation**: Strict Pydantic schemas on FastAPI endpoints, deterministic score range checks (`0..max_score`), schedule bounds checks (`0 < daily_hours <= 16`, `exam_date >= start_date`), and explicit validation inside every FastMCP tool.
9. **Timeouts & Safe Errors**: Configurable Groq API timeout/retries (`GROQ_TIMEOUT_SECONDS`, `GROQ_MAX_RETRIES`), MCP STDIO timeout (`MCP_TIMEOUT_SECONDS`), and generic `500` error messages that avoid leaking stack traces or secrets.

## 3. Data Privacy Considerations

- Student marks, study plans, and conversations remain stored locally in SQLite inside `artifacts/`.
- Uploaded PDFs and vector artifacts are excluded from Git via `.gitignore`.
- No API keys or passwords are stored in SQLite tables.

## 4. Limitations & Future Production Hardening

The following controls are **out of scope for the 8-hour MVP** and recommended before production deployment:

- **Authentication & Authorization**: Add JWT/OAuth2 identity verification (currently `student_id` is client-supplied rather than cryptographically authenticated).
- **Rate Limiting & Quotas**: Add API gateway or FastAPI middleware rate limits per user/IP.
- **HTTPS / TLS Termination**: Serve behind a reverse proxy (Nginx/Traefik/Cloud Ingress) with TLS.
- **Encrypted Storage & Secret Manager**: Migrate secrets to Vault/AWS Secrets Manager and enable encryption at rest for SQLite/PostgreSQL.
- **Sandboxed PDF Parsing**: Isolate PDF parsing inside a memory/CPU-limited worker container to mitigate zero-day parser exploits.
- **Persistent MCP Daemon**: For high concurrency, deploy FastMCP over authenticated Streamable HTTP instead of per-call STDIO subprocesses.
- **Automated Prompt-Injection & Jailbreak Red-Teaming**: Integrate CI security tests specifically probing malicious PDF payloads.

