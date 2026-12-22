"""Evaluate ATRAS RAG retrieval quality and latency, logging actual metrics to MLflow."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.services.mlflow_service import log_evaluation_run
from app.services.rag_service import get_rag_service


def _is_relevant_chunk(chunk: dict[str, Any], item: dict[str, Any]) -> bool:
    """Determine chunk relevance using expected source/page when provided, else keywords."""
    expected_source = item.get("expected_source")
    expected_pages = item.get("expected_pages") or []
    expected_keywords = [k.lower() for k in (item.get("expected_keywords") or [])]

    source_match = (
        expected_source is None
        or chunk.get("source_filename", "").lower() == expected_source.lower()
    )
    if expected_pages:
        return source_match and int(chunk.get("page_number", -1)) in expected_pages

    if expected_keywords:
        text = chunk.get("text", "").lower()
        return source_match and any(kw in text for kw in expected_keywords)

    return False


def evaluate_dataset(
    dataset_path: Path,
    method: str = "hybrid_rrf",
    use_reranker: bool = True,
    k: int = 4,
    output_path: Path | None = None,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Run retrieval evaluation on a manually verified dataset."""
    settings = get_settings()
    rag = get_rag_service()

    if not rag.is_indexed:
        raise RuntimeError(
            "No syllabus PDFs are indexed yet. Place official PDFs in data/syllabus/ "
            "and ingest them before running evaluation."
        )

    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = payload.get("questions", [])
    if not questions:
        raise ValueError("Evaluation dataset contains no questions.")

    precisions: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    retrieval_latencies: list[float] = []
    rerank_latencies: list[float] = []
    total_latencies: list[float] = []
    grounded_hits = 0
    unanswerable_checks = 0
    unanswerable_refusals = 0
    per_question: list[dict[str, Any]] = []

    for item in questions:
        question = item["question"]
        answerable = bool(item.get("answerable", True))

        t0 = time.perf_counter()
        result = rag.search(
            query=question,
            top_k=settings.retrieval_top_k,
            rerank_top_k=k,
            method=method,
            use_reranker=use_reranker,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        hits = result.get("results", [])
        retrieval_latencies.append(float(result.get("retrieval_latency_ms", 0.0)))
        rerank_latencies.append(float(result.get("rerank_latency_ms", 0.0)))
        total_latencies.append(total_ms)

        if not answerable:
            unanswerable_checks += 1
            max_rerank = max(
                (float(h["rerank_score"]) for h in hits if h.get("rerank_score") is not None),
                default=-999.0,
            )
            refused = (not hits) or (max_rerank < settings.min_rerank_score)
            if refused:
                unanswerable_refusals += 1
            per_question.append(
                {
                    "id": item["id"],
                    "question": question,
                    "answerable": False,
                    "refused_properly": refused,
                    "max_rerank_score": round(max_rerank, 4) if hits else None,
                    "total_latency_ms": total_ms,
                }
            )
            continue

        rel_flags = [_is_relevant_chunk(h, item) for h in hits]
        relevant_count = sum(1 for flag in rel_flags if flag)
        precision_at_k = relevant_count / max(len(hits), 1)
        # Expected relevant target count: expected pages if provided, else 1
        total_expected = max(len(item.get("expected_pages") or []), 1)
        recall_at_k = min(relevant_count / total_expected, 1.0)

        rr = 0.0
        for rank, flag in enumerate(rel_flags, start=1):
            if flag:
                rr = 1.0 / rank
                break

        precisions.append(precision_at_k)
        recalls.append(recall_at_k)
        mrrs.append(rr)
        if relevant_count > 0:
            grounded_hits += 1

        per_question.append(
            {
                "id": item["id"],
                "question": question,
                "answerable": True,
                f"precision_at_{k}": round(precision_at_k, 4),
                f"recall_at_{k}": round(recall_at_k, 4),
                "reciprocal_rank": round(rr, 4),
                "retrieval_latency_ms": result.get("retrieval_latency_ms", 0.0),
                "rerank_latency_ms": result.get("rerank_latency_ms", 0.0),
                "total_latency_ms": total_ms,
                "citations": result.get("citations", []),
            }
        )

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    metrics = {
        f"precision_at_{k}": _avg(precisions),
        f"recall_at_{k}": _avg(recalls),
        "mrr": _avg(mrrs),
        "grounded_hit_rate": round(grounded_hits / max(len(precisions), 1), 4),
        "unanswerable_refusal_rate": (
            round(unanswerable_refusals / unanswerable_checks, 4)
            if unanswerable_checks
            else 0.0
        ),
        "avg_retrieval_latency_ms": _avg(retrieval_latencies),
        "avg_rerank_latency_ms": _avg(rerank_latencies),
        "avg_total_latency_ms": _avg(total_latencies),
    }

    report = {
        "params": {
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model if use_reranker else "none",
            "retrieval_method": method,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieval_top_k": settings.retrieval_top_k,
            "rerank_top_k": k,
            "indexed_chunks": rag.chunk_count,
        },
        "metrics": metrics,
        "results": per_question,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if log_to_mlflow:
        run_id = log_evaluation_run(
            params=report["params"],
            metrics=metrics,
            artifact_paths=[str(output_path)] if output_path else None,
            run_name=f"eval_{method}_rerank_{use_reranker}",
        )
        report["mlflow_run_id"] = run_id

    return report


if __name__ == "__main__":
    ds = REPO_ROOT / "evaluation" / "dataset.json"
    out = REPO_ROOT / "evaluation" / "latest_results.json"
    summary = evaluate_dataset(dataset_path=ds, output_path=out)
    print(json.dumps(summary["metrics"], indent=2))

