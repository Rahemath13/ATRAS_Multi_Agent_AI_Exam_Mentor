"""Configurable text chunking with metadata and topic heuristic extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.pdf_loader import PageDocument

_HEADING_RE = re.compile(
    r"^(?:"
    r"[A-Z]{2,4}\d{3}[A-Z]{1,3}\s*:\s*[^\n]{3,90}|"
    r"(?:UNIT|Unit|Module|Chapter|Section|Topic)\s*[-–]?\s*(?:[IVXLCDM]+|\d+)[:.\-\s]*[^\n]{0,80}|"
    r"\d{1,2}\.\d+(?:\.\d+)*\s+[A-Z][^\n]{3,75}"
    r")$",
    re.MULTILINE,
)


@dataclass
class TextChunk:
    """A single indexed syllabus chunk with complete provenance metadata."""

    chunk_id: str
    text: str
    source_filename: str
    page_number: int
    subject: str
    topic: str | None = None
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source_filename": self.source_filename,
            "page_number": self.page_number,
            "subject": self.subject,
            "topic": self.topic,
            "chunk_index": self.chunk_index,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextChunk:
        return cls(
            chunk_id=data["chunk_id"],
            text=data["text"],
            source_filename=data["source_filename"],
            page_number=int(data["page_number"]),
            subject=data.get("subject", "General"),
            topic=data.get("topic"),
            chunk_index=int(data.get("chunk_index", 0)),
            metadata=dict(data.get("metadata", {})),
        )


def detect_topic(text: str, fallback: str | None = None) -> str | None:
    """Extract a likely unit/module/section heading as chunk topic."""
    match = _HEADING_RE.search(text)
    if match:
        heading = " ".join(match.group(0).split()).strip(" .:-")
        return heading[:100]
    return fallback


def chunk_pages(
    pages: list[PageDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split page-level documents into overlapping chunks preserving page numbers."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[TextChunk] = []
    last_topic_by_doc: dict[str, str | None] = {}

    for page in pages:
        doc_key = page.source_filename
        pieces = splitter.split_text(page.text)
        current_topic = last_topic_by_doc.get(doc_key)

        for idx, piece in enumerate(pieces):
            text = piece.strip()
            if not text:
                continue
            detected = detect_topic(text, fallback=current_topic)
            if detected:
                current_topic = detected
                last_topic_by_doc[doc_key] = detected

            chunk_id = f"{page.source_filename}::p{page.page_number}::c{idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=text,
                    source_filename=page.source_filename,
                    page_number=page.page_number,
                    subject=page.subject,
                    topic=detected,
                    chunk_index=idx,
                    metadata={
                        **page.metadata,
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap,
                    },
                )
            )

    return chunks

