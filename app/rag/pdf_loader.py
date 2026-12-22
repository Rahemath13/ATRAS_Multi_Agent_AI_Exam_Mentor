"""PyMuPDF syllabus PDF loader with validation and metadata preservation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

PDF_MAGIC_BYTES = b"%PDF-"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class PDFValidationError(ValueError):
    """Raised when an uploaded or local PDF fails security/format validation."""


@dataclass
class PageDocument:
    """Extracted text and metadata for a single PDF page."""

    text: str
    page_number: int
    source_filename: str
    subject: str
    metadata: dict[str, Any] = field(default_factory=dict)


def sanitize_filename(filename: str) -> str:
    """Produce a safe server-side filename stripping paths and special characters."""
    base = Path(filename).name
    stem = Path(base).stem
    safe_stem = _SAFE_NAME_RE.sub("_", stem).strip("._-") or "syllabus"
    safe_stem = safe_stem[:100]
    return f"{safe_stem}.pdf"


def validate_pdf_bytes(content: bytes, filename: str, max_size_bytes: int) -> None:
    """Validate uploaded PDF extension, magic header, and size limits."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFValidationError("Only .pdf files are supported.")
    if not content:
        raise PDFValidationError("Uploaded PDF file is empty.")
    if len(content) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise PDFValidationError(
            f"PDF exceeds maximum allowed size of {max_mb:.1f} MB."
        )
    if not content.lstrip()[:16].startswith(PDF_MAGIC_BYTES):
        raise PDFValidationError("Invalid PDF file header.")


def compute_sha256(content: bytes) -> str:
    """Return hex SHA-256 hash of file content."""
    return hashlib.sha256(content).hexdigest()


def clean_text(text: str) -> str:
    """Normalize whitespace and strip non-printable control characters."""
    if not text:
        return ""
    # Replace null/control characters (keep newline and tab)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Normalize CRLF/CR
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse repeated spaces/tabs on a single line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Fix hyphenated line breaks like "back-\npropagation"
    cleaned = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)
    # Collapse 3+ consecutive newlines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def infer_subject_from_filename(filename: str) -> str:
    """Infer a human-readable subject name from a PDF filename."""
    stem = Path(filename).stem
    stem = re.sub(r"[_-]+", " ", stem).strip()
    return stem.title() if stem else "General"


def load_pdf(
    file_path: Path,
    subject: str | None = None,
    display_filename: str | None = None,
) -> tuple[list[PageDocument], dict[str, Any]]:
    """Extract cleaned page-level documents and metadata from a PDF via PyMuPDF."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise PDFValidationError(f"PDF file not found: {path.name}")

    source_filename = display_filename or path.name
    doc_subject = (subject or "").strip() or infer_subject_from_filename(source_filename)

    pages: list[PageDocument] = []
    try:
        with pymupdf.open(str(path)) as pdf:
            raw_meta = {
                k: str(v)
                for k, v in (pdf.metadata or {}).items()
                if v not in (None, "")
            }
            page_count = pdf.page_count
            for idx in range(page_count):
                page = pdf.load_page(idx)
                extracted = clean_text(page.get_text("text"))
                if not extracted:
                    continue
                pages.append(
                    PageDocument(
                        text=extracted,
                        page_number=idx + 1,
                        source_filename=source_filename,
                        subject=doc_subject,
                        metadata={
                            **raw_meta,
                            "total_pages": page_count,
                        },
                    )
                )
    except PDFValidationError:
        raise
    except Exception as exc:
        raise PDFValidationError(f"Failed to read PDF '{source_filename}': {exc}") from exc

    summary = {
        "source_filename": source_filename,
        "subject": doc_subject,
        "page_count": page_count,
        "non_empty_pages": len(pages),
        "pdf_metadata": raw_meta,
    }
    return pages, summary


def load_syllabus_directory(
    directory: Path,
    subject_map: dict[str, str] | None = None,
) -> tuple[list[PageDocument], list[dict[str, Any]]]:
    """Load all PDF files inside a syllabus directory."""
    all_pages: list[PageDocument] = []
    summaries: list[dict[str, Any]] = []
    if not directory.exists():
        return all_pages, summaries

    for pdf_path in sorted(directory.glob("*.pdf")):
        subject = (subject_map or {}).get(pdf_path.name)
        pages, summary = load_pdf(pdf_path, subject=subject)
        all_pages.extend(pages)
        summaries.append(summary)

    return all_pages, summaries
