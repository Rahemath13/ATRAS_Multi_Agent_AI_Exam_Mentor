FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/artifacts/hf_cache

WORKDIR /app

# Install minimal system deps (curl for healthcheck, libgomp1 for FAISS/OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /usr/local/bin/uv

# Install locked dependencies first for better layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-cache

# Copy application source, official syllabus PDFs, and pre-built FAISS index
COPY app ./app
COPY mcp_server ./mcp_server
COPY frontend ./frontend
COPY evaluation ./evaluation
COPY data/syllabus ./data/syllabus
COPY artifacts/faiss_index ./artifacts/faiss_index

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "uv run --no-dev uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

