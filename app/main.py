"""FastAPI application entrypoint for ATRAS Multi-Agent AI Exam Mentor."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings
from app.database.session import init_db
from app.graph.workflow import ATRASWorkflowManager
from app.logging_config import configure_logging
from app.services.rag_service import get_rag_service

settings = get_settings()
configure_logging(level=settings.log_level, use_stderr=False)
logger = logging.getLogger("atras.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite DB, load FAISS/BM25 index, and compile LangGraph workflow."""
    settings.ensure_directories()
    init_db()
    rag = get_rag_service()
    logger.info(
        "RAG status on startup: indexed=%s, chunks=%d",
        rag.is_indexed,
        rag.chunk_count,
    )
    app.state.workflow_manager = ATRASWorkflowManager(rag_service=rag)
    yield
    app.state.workflow_manager.close()
    logger.info("ATRAS shutdown complete.")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Multi-Agent AI Examination Mentor combining LangGraph orchestration, "
            "Hybrid RAG (FAISS + BM25 + RRF + Cross-Encoder Reranking), "
            "deterministic performance analytics, validated study planning, "
            "FastMCP tool integration, and persistent session memory."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()

