FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/artifacts/hf_cache \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    USE_RERANKER=false \
    MLFLOW_ENABLED=false \
    ENABLE_MCP=false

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

# Pre-download embedding model into image so first /chat is fast and never times out
RUN uv run --no-dev python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "uv run --no-dev uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

