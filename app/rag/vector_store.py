"""FAISS CPU vector store with local persistence and metadata synchronization."""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.rag.chunking import TextChunk
from app.rag.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)

INDEX_FILENAME = "index.faiss"
CHUNKS_FILENAME = "chunks.json"
MANIFEST_FILENAME = "manifest.json"


class FAISSVectorStore:
    """Persistent FAISS IndexFlatIP (cosine similarity over normalized vectors)."""

    def __init__(
        self,
        index_dir: Path,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.embedding_provider = embedding_provider
        self._index: faiss.Index | None = None
        self._chunks: list[TextChunk] = []
        self._manifest: dict[str, Any] = {}
        self._lock = threading.RLock()

    @property
    def is_ready(self) -> bool:
        return self._index is not None and len(self._chunks) > 0

    @property
    def chunks(self) -> list[TextChunk]:
        return list(self._chunks)

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    def build(self, chunks: list[TextChunk], save: bool = True) -> dict[str, Any]:
        """Build a fresh FAISS index from chunks and optionally save to disk."""
        with self._lock:
            if not chunks:
                self._index = None
                self._chunks = []
                self._manifest = {
                    "embedding_model": self.embedding_provider.model_name,
                    "chunk_count": 0,
                    "dimension": 0,
                    "updated_at": datetime.now(UTC).isoformat(),
                }
                if save:
                    self.clear_disk()
                return self.manifest

            texts = [c.text for c in chunks]
            embeddings = self.embedding_provider.embed_documents(texts)
            if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
                raise ValueError("Embedding matrix shape mismatch with chunk count.")

            faiss.normalize_L2(embeddings)
            dim = int(embeddings.shape[1])
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings.astype(np.float32))

            self._index = index
            self._chunks = list(chunks)
            self._manifest = {
                "embedding_model": self.embedding_provider.model_name,
                "chunk_count": len(chunks),
                "dimension": dim,
                "sources": sorted({c.source_filename for c in chunks}),
                "updated_at": datetime.now(UTC).isoformat(),
            }

            if save:
                self.save()
            logger.info(
                "Built FAISS index with %d chunks (dim=%d, model=%s)",
                len(chunks),
                dim,
                self.embedding_provider.model_name,
            )
            return self.manifest

    def save(self) -> None:
        """Persist FAISS index, chunks metadata, and manifest atomically."""
        with self._lock:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            if self._index is None:
                return
            index_path = self.index_dir / INDEX_FILENAME
            chunks_path = self.index_dir / CHUNKS_FILENAME
            manifest_path = self.index_dir / MANIFEST_FILENAME

            faiss.write_index(self._index, str(index_path))
            chunks_path.write_text(
                json.dumps([c.to_dict() for c in self._chunks], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            manifest_path.write_text(
                json.dumps(self._manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def clear_disk(self) -> None:
        """Remove persisted index artifacts."""
        for fname in (INDEX_FILENAME, CHUNKS_FILENAME, MANIFEST_FILENAME):
            target = self.index_dir / fname
            if target.exists():
                target.unlink()

    def load(self) -> bool:
        """Load an existing FAISS index and metadata from disk if compatible."""
        with self._lock:
            index_path = self.index_dir / INDEX_FILENAME
            chunks_path = self.index_dir / CHUNKS_FILENAME
            manifest_path = self.index_dir / MANIFEST_FILENAME
            if not (index_path.exists() and chunks_path.exists()):
                return False

            try:
                manifest = (
                    json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest_path.exists()
                    else {}
                )
                stored_model = manifest.get("embedding_model")
                if stored_model and stored_model != self.embedding_provider.model_name:
                    logger.warning(
                        "FAISS index embedding model mismatch (%s != %s); rebuild required.",
                        stored_model,
                        self.embedding_provider.model_name,
                    )
                    return False

                index = faiss.read_index(str(index_path))
                raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                chunks = [TextChunk.from_dict(item) for item in raw_chunks]
                if index.ntotal != len(chunks):
                    logger.warning(
                        "FAISS index count (%d) != metadata count (%d); skipping load.",
                        index.ntotal,
                        len(chunks),
                    )
                    return False

                self._index = index
                self._chunks = chunks
                self._manifest = manifest
                logger.info("Loaded FAISS index with %d chunks.", len(chunks))
                return True
            except Exception as exc:
                logger.exception("Failed to load FAISS index: %s", exc)
                return False

    def search(self, query: str, top_k: int = 12) -> list[tuple[TextChunk, float]]:
        """Run semantic similarity search returning (chunk, cosine_score) pairs."""
        with self._lock:
            if not self.is_ready or self._index is None:
                return []
            if not query.strip():
                return []

            q_vec = self.embedding_provider.embed_query(query).astype(np.float32).reshape(1, -1)
            faiss.normalize_L2(q_vec)
            limit = min(top_k, len(self._chunks))
            scores, indices = self._index.search(q_vec, limit)

            results: list[tuple[TextChunk, float]] = []
            for score, idx in zip(scores[0], indices[0], strict=False):
                if idx < 0 or idx >= len(self._chunks):
                    continue
                results.append((self._chunks[int(idx)], float(score)))
            return results

