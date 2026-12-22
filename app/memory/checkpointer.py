"""Persistent SQLite-backed LangGraph checkpointer and session history helpers."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import get_settings

logger = logging.getLogger(__name__)


def create_sqlite_checkpointer(db_path: Path | None = None) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Create a persistent SQLite-backed LangGraph checkpointer."""
    target = Path(db_path) if db_path is not None else get_settings().resolved_checkpoint_db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    saver = SqliteSaver(conn)
    saver.setup()
    logger.info("Initialized LangGraph SQLite checkpointer at %s", target)
    return saver, conn


def serialize_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain message objects into clean JSON-serializable dicts."""
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        role = getattr(msg, "type", "unknown")
        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        serialized.append(
            {
                "role": role,
                "content": content,
            }
        )
    return serialized


def format_history_for_prompt(messages: list[BaseMessage], max_turns: int = 8) -> str:
    """Render recent conversation turns for follow-up coreference resolution."""
    recent = messages[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in recent:
        role = getattr(msg, "type", "message")
        label = "Student" if role == "human" else "Mentor"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        lines.append(f"{label}: {content.strip()}")
    return "\n".join(lines)

