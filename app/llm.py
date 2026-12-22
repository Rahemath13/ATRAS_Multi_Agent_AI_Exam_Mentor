"""Shared Groq LLM factory with timeout, retries, and graceful error handling."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langchain_groq import ChatGroq

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM provider is not configured with a valid API key."""


def is_llm_configured(settings: Settings | None = None) -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is available."""
    cfg = settings or get_settings()
    key = (cfg.groq_api_key or "").strip()
    return bool(key) and key != "your_groq_api_key_here"


def create_chat_llm(
    settings: Settings | None = None,
    temperature: float | None = None,
    **kwargs: Any,
) -> ChatGroq:
    """Create a configured ChatGroq client with retries and request timeout."""
    cfg = settings or get_settings()
    if not is_llm_configured(cfg):
        raise LLMConfigurationError(
            "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file."
        )

    return ChatGroq(
        api_key=cfg.groq_api_key,
        model=cfg.groq_model,
        temperature=cfg.groq_temperature if temperature is None else temperature,
        timeout=cfg.groq_timeout_seconds,
        max_retries=cfg.groq_max_retries,
        **kwargs,
    )


@lru_cache(maxsize=1)
def get_shared_llm() -> ChatGroq:
    """Return a shared ChatGroq instance reused across agents."""
    cfg = get_settings()
    logger.info("Initializing shared Groq LLM client (model=%s)", cfg.groq_model)
    return create_chat_llm(cfg)

