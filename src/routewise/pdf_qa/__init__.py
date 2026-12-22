"""PDF-based question answering and downloadable ReportLab PDF report generation."""

from routewise.pdf_qa.extractor import (
    PdfExtractionError,
    PdfExtractionResult,
    PdfValidationError,
    compute_sha256_hex,
    extract_pdf_questions,
    extract_questions_in_order,
    sanitize_filename,
    validate_uploaded_pdf,
)
from routewise.pdf_qa.processor import PdfQaProcessor
from routewise.pdf_qa.report_generator import generate_qa_pdf_report
from routewise.pdf_qa.repository import (
    PdfQaAccessError,
    PdfQaRepository,
    StoredQuestionDocument,
)

__all__ = [
    "PdfExtractionError",
    "PdfExtractionResult",
    "PdfQaAccessError",
    "PdfQaProcessor",
    "PdfQaRepository",
    "PdfValidationError",
    "StoredQuestionDocument",
    "compute_sha256_hex",
    "extract_pdf_questions",
    "extract_questions_in_order",
    "generate_qa_pdf_report",
    "sanitize_filename",
    "validate_uploaded_pdf",
]
