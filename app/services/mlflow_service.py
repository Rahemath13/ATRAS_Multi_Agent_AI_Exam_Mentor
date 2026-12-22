"""MLflow experiment tracking wrapper for retrieval, latency, and evaluation metrics."""

from __future__ import annotations

import logging
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)


def _mlflow_available() -> bool:
    settings = get_settings()
    if not settings.mlflow_enabled:
        return False
    try:
        import mlflow  # noqa: F401

        return True
    except ImportError:
        return False


def log_rag_interaction(
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    run_name: str = "rag_query",
) -> bool:
    """Log a single RAG query or workflow execution safely to MLflow."""
    if not _mlflow_available():
        return False

    settings = get_settings()
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.resolved_mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            if tags:
                mlflow.set_tags({k: str(v)[:250] for k, v in tags.items()})
        return True
    except Exception as exc:
        logger.warning("MLflow logging skipped due to error: %s", exc)
        return False


def log_evaluation_run(
    params: dict[str, Any],
    metrics: dict[str, float],
    artifact_paths: list[str] | None = None,
    run_name: str = "rag_evaluation",
) -> str | None:
    """Log an evaluation benchmark run and optional report artifacts to MLflow."""
    if not _mlflow_available():
        return None

    settings = get_settings()
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.resolved_mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for path in artifact_paths or []:
                try:
                    mlflow.log_artifact(path)
                except Exception as art_exc:
                    logger.warning("Could not log artifact %s: %s", path, art_exc)
            return run.info.run_id
    except Exception as exc:
        logger.warning("MLflow evaluation logging failed: %s", exc)
        return None

