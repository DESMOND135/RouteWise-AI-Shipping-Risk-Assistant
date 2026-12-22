"""PDF validation, SHA-256 hashing, text/PaddleOCR extraction, and ordered question parsing.

Security notes:
- Validates file extension, MIME type, non-empty size, maximum byte limit, and `%PDF-`
  magic header before parsing.
- Uploaded question PDFs are NEVER indexed into `compliance_chunks` or the RAG vector store.
- Extracted question text is treated as untrusted input and always passes through
  RouteWise's input/output guardrails inside the LangGraph orchestrator.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from routewise.observability.logging_config import get_logger

logger = get_logger("routewise.pdf_qa.extractor")

_ALLOWED_CONTENT_TYPES = {
    "",
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}
_MIN_PYPDF_CHARS_PER_PAGE = 20
_MAX_QUESTION_CHARS = 1500

# Matches leading numbered / Q-prefixed / bulleted markers: "1.", "1)", "Q1:", "Question 2:", "- ", "• "
_NUMBERED_PREFIX_RE = re.compile(
    r"^\s*(?:(?:Q(?:uestion)?\s*#?\s*\d+\s*[:.)\-])|(?:\d{1,3}\s*[.)])|(?:[•\-\*]\s+))\s*(.+)$",
    re.IGNORECASE,
)
_HEADER_NOISE_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|confidential|draft|table\s+of\s+contents)\s*$",
    re.IGNORECASE,
)
_QUESTION_STARTERS_RE = re.compile(
    r"^(?:what|which|who|when|where|why|how|is|are|can|could|should|does|do|did|will|"
    r"assess|check|explain|list|summarize|describe|verify|confirm|identify|provide|tell|give)\b",
    re.IGNORECASE,
)

# Lazy singleton for PaddleOCR so unused free-tier deployments pay zero RAM overhead
_PADDLE_OCR_INSTANCE: Any | None = None


class PdfValidationError(ValueError):
    """Raised when an uploaded file fails type, magic-header, or size validation."""


class PdfExtractionError(RuntimeError):
    """Raised when a PDF cannot be parsed (corrupted, encrypted, or unreadable)."""


@dataclass
class PdfExtractionResult:
    filename: str
    sha256_hash: str
    file_size_bytes: int
    page_count: int
    extraction_method: str  # "pypdf" | "paddleocr" | "pypdf+paddleocr"
    questions: list[str] = field(default_factory=list)
    ocr_pages: int = 0
    warnings: list[str] = field(default_factory=list)


def compute_sha256_hex(content: bytes) -> str:
    """Generate a lowercase hex SHA-256 content hash using Python hashlib."""
    return hashlib.sha256(content).hexdigest()


def sanitize_filename(filename: str | None) -> str:
    """Strip directory paths and control characters from an uploaded filename."""
    raw = (filename or "uploaded_questions.pdf").replace("\\", "/")
    base = Path(raw).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\s]", "_", base).strip()
    if not cleaned:
        cleaned = "uploaded_questions.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:120]


def validate_uploaded_pdf(
    filename: str | None,
    content_type: str | None,
    file_bytes: bytes,
    max_mb: int = 20,
) -> str:
    """Validate uploaded PDF extension, MIME type, byte size, and `%PDF-` header.

    Returns the sanitized filename or raises `PdfValidationError`.
    """
    raw_name = (filename or "").strip()
    if not raw_name or not raw_name.lower().endswith(".pdf"):
        raise PdfValidationError("Only PDF (.pdf) files are accepted.")

    norm_ct = (content_type or "").split(";")[0].strip().lower()
    if norm_ct not in _ALLOWED_CONTENT_TYPES:
        raise PdfValidationError(
            f"Unsupported content type '{norm_ct}'. Please upload a valid PDF document."
        )

    if not file_bytes:
        raise PdfValidationError("The uploaded PDF file is empty.")

    max_bytes = max(1, int(max_mb)) * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise PdfValidationError(
            f"File exceeds the maximum allowed size of {max_mb} MB."
        )

    # Check standard PDF magic header within the first 1024 bytes
    if b"%PDF-" not in file_bytes[:1024]:
        raise PdfValidationError(
            "Invalid PDF file signature: the uploaded file does not contain a valid PDF header."
        )

    return sanitize_filename(raw_name)


def _get_paddle_ocr_engine() -> Any:
    """Lazily initialize PaddleOCR only when scanned pages actually require OCR."""
    global _PADDLE_OCR_INSTANCE
    if _PADDLE_OCR_INSTANCE is None:
        from paddleocr import PaddleOCR

        _PADDLE_OCR_INSTANCE = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    return _PADDLE_OCR_INSTANCE


def _render_pdf_page_to_rgb_array(file_bytes: bytes, page_index_zero_based: int) -> Any:
    """Render a single PDF page to an RGB numpy array via PyMuPDF (`fitz`) or `pdf2image`."""
    import numpy as np

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        try:
            page = doc.load_page(page_index_zero_based)
            pix = page.get_pixmap(dpi=200, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            return arr
        finally:
            doc.close()
    except ImportError:
        from pdf2image import convert_from_bytes

        images = convert_from_bytes(
            file_bytes,
            first_page=page_index_zero_based + 1,
            last_page=page_index_zero_based + 1,
            dpi=200,
        )
        if not images:
            return None
        return np.array(images[0].convert("RGB"))


def _ocr_pdf_page_with_paddle(file_bytes: bytes, page_index_zero_based: int) -> str:
    """Run PaddleOCR on a single scanned PDF page and return extracted text."""
    rgb_array = _render_pdf_page_to_rgb_array(file_bytes, page_index_zero_based)
    if rgb_array is None:
        return ""
    ocr = _get_paddle_ocr_engine()
    result = ocr.ocr(rgb_array, cls=True)
    lines: list[str] = []
    for block in result or []:
        for entry in block or []:
            if entry and len(entry) >= 2 and entry[1]:
                text_val = str(entry[1][0]).strip()
                if text_val:
                    lines.append(text_val)
    return "\n".join(lines).strip()


def _clean_question_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    cleaned = re.sub(r"^[\-\*•\s]+", "", cleaned).strip()
    if len(cleaned) > _MAX_QUESTION_CHARS:
        cleaned = cleaned[:_MAX_QUESTION_CHARS].rstrip()
    return cleaned


def extract_questions_in_order(
    raw_text: str,
    max_questions: int = 20,
) -> tuple[list[str], int]:
    """Identify questions from extracted PDF text while preserving their original order.

    Supports:
    - Numbered or labeled lists (`1. ...`, `2) ...`, `Q1: ...`, `Question 3: ...`),
      including multi-line wrapped items.
    - Bulleted items (`- ...`, `• ...`).
    - Standalone interrogative sentences ending in `?`.

    Returns `(ordered_questions, truncated_count)`.
    """
    if not raw_text or not raw_text.strip():
        return [], 0

    raw_lines = [line.strip() for line in raw_text.splitlines()]
    candidates: list[str] = []

    current_item: list[str] = []
    in_numbered_item = False

    def _flush_current() -> None:
        nonlocal current_item, in_numbered_item
        if current_item:
            joined = _clean_question_text(" ".join(current_item))
            if len(joined) >= 6:
                candidates.append(joined)
        current_item = []
        in_numbered_item = False

    for line in raw_lines:
        if not line:
            _flush_current()
            continue
        if _HEADER_NOISE_RE.match(line):
            continue

        m = _NUMBERED_PREFIX_RE.match(line)
        if m:
            _flush_current()
            body = m.group(1).strip()
            if body:
                current_item = [body]
                in_numbered_item = True
            continue

        if in_numbered_item:
            # Continue multi-line wrapped numbered question
            current_item.append(line)
            continue

        # Unnumbered line: collect into buffer and split on '?' boundaries when present
        if "?" in line:
            parts = re.split(r"(?<=\?)\s+", line)
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if part.endswith("?"):
                    if current_item:
                        current_item.append(part)
                        _flush_current()
                    else:
                        q = _clean_question_text(part)
                        if len(q) >= 6:
                            candidates.append(q)
                else:
                    current_item.append(part)
        else:
            # Keep building a potential multi-line question only if it looks like one or already started
            if current_item or _QUESTION_STARTERS_RE.match(line):
                current_item.append(line)

    _flush_current()

    # Keep candidates that end with '?' OR came from explicit numbered/question-starter items
    ordered: list[str] = []
    seen_norm: set[str] = set()
    for cand in candidates:
        if not (cand.endswith("?") or _QUESTION_STARTERS_RE.match(cand) or len(cand.split()) >= 4):
            continue
        norm_key = cand.lower()
        if norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)
        ordered.append(cand)

    cap = max(1, int(max_questions))
    if len(ordered) > cap:
        return ordered[:cap], len(ordered) - cap
    return ordered, 0


def extract_pdf_questions(
    filename: str | None,
    content_type: str | None,
    file_bytes: bytes,
    max_mb: int = 20,
    max_pages: int = 100,
    max_questions: int = 100,
    enable_ocr_fallback: bool = True,
) -> PdfExtractionResult:
    """Validate, hash, extract text (pypdf + PaddleOCR fallback), and parse ordered questions."""
    safe_name = validate_uploaded_pdf(
        filename=filename,
        content_type=content_type,
        file_bytes=file_bytes,
        max_mb=max_mb,
    )
    sha256_hash = compute_sha256_hex(file_bytes)

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        logger.warning(
            "Uploaded PDF could not be parsed: %s",
            type(exc).__name__,
            extra={"event": "pdf_qa_parse_failed"},
        )
        raise PdfExtractionError(
            "Unable to parse the uploaded PDF. The file may be corrupted or unsupported."
        ) from exc

    if getattr(reader, "is_encrypted", False):
        try:
            decrypted = reader.decrypt("")
            if not decrypted:
                raise PdfExtractionError(
                    "The uploaded PDF is password-protected. Please upload an unlocked PDF."
                )
        except PdfExtractionError:
            raise
        except Exception as exc:
            raise PdfExtractionError(
                "The uploaded PDF is password-protected and cannot be read."
            ) from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise PdfExtractionError("The uploaded PDF contains no readable pages.")

    if total_pages > max_pages:
        raise PdfValidationError(
            f"PDF '{safe_name}' has {total_pages} pages, which exceeds the maximum "
            f"allowed limit of {max_pages} pages per PDF."
        )

    warnings: list[str] = []
    pages_to_read = total_pages

    page_texts: list[str] = []
    pypdf_pages = 0
    ocr_pages = 0
    ocr_failed_pages = 0

    for page_idx in range(pages_to_read):
        try:
            text = (reader.pages[page_idx].extract_text() or "").strip()
        except Exception:
            text = ""

        if len(re.sub(r"\s+", "", text)) >= _MIN_PYPDF_CHARS_PER_PAGE:
            page_texts.append(text)
            pypdf_pages += 1
        elif enable_ocr_fallback:
            try:
                ocr_text = _ocr_pdf_page_with_paddle(file_bytes, page_idx)
                if ocr_text:
                    page_texts.append(ocr_text)
                    ocr_pages += 1
                else:
                    ocr_failed_pages += 1
            except Exception as exc:
                ocr_failed_pages += 1
                logger.warning(
                    "PaddleOCR fallback failed on page %d (%s).",
                    page_idx + 1,
                    type(exc).__name__,
                    extra={"event": "pdf_qa_ocr_fallback_failed", "page": page_idx + 1},
                )
        else:
            ocr_failed_pages += 1

    if ocr_failed_pages > 0:
        warnings.append(
            f"{ocr_failed_pages} page(s) contained little or no selectable text and could not be "
            "extracted via OCR."
        )

    combined_text = "\n\n".join(t for t in page_texts if t).strip()
    questions, truncated = extract_questions_in_order(combined_text, max_questions=max_questions)
    if truncated > 0:
        warnings.append(
            f"Extracted {len(questions) + truncated} questions; processed the first "
            f"{len(questions)} in original order (limit: {max_questions})."
        )
    if not questions:
        warnings.append(
            "No clear questions were detected in the uploaded PDF. Use numbered questions "
            "(e.g. '1. ...?') or sentences ending with '?'."
        )

    if pypdf_pages > 0 and ocr_pages > 0:
        method = "pypdf+paddleocr"
    elif ocr_pages > 0:
        method = "paddleocr"
    else:
        method = "pypdf"

    return PdfExtractionResult(
        filename=safe_name,
        sha256_hash=sha256_hash,
        file_size_bytes=len(file_bytes),
        page_count=total_pages,
        extraction_method=method,
        questions=questions,
        ocr_pages=ocr_pages,
        warnings=warnings,
    )
