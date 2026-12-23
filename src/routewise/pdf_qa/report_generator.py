"""Clean, business-friendly PDF Q&A report generator built with ReportLab.

Technical metadata (SHA-256 hashes, run IDs, user/tenant IDs, extraction methods,
tool names, and internal review IDs) remains in the database and logs—never in
the user-facing downloadable PDF report.

Every answer is validated through `check_output()` output guardrails and XML-escaped
before ReportLab renders the PDF.
"""

from __future__ import annotations

import io
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

from routewise.observability.logging_config import scrub_text
from routewise.schemas import PdfQaRunResponse
from routewise.security.guardrails import check_output

_INTERNAL_ID_RE = re.compile(r"\(\s*(?:rev|pdfqa|qdoc|req|conv)-[a-z0-9]+\s*\)", re.IGNORECASE)


def _safe_xml(text: str) -> str:
    """Scrub secrets/PII, escape XML entities, and convert newlines to `<br/>`."""
    cleaned = scrub_text(text or "")
    cleaned = _INTERNAL_ID_RE.sub("", cleaned).strip()
    escaped = escape(cleaned)
    return escaped.replace("\r\n", "\n").replace("\n", "<br/>")


def _format_source_name(document_name: str) -> str:
    """Turn a filename like `FICTIONAL_Maritime_Dairy_Cold_Chain_SOP_2026.pdf` into a readable title."""
    name = re.sub(r"\.pdf$", "", (document_name or "").strip(), flags=re.IGNORECASE)
    name = name.replace("_", " ").strip()
    if name.upper().startswith("FICTIONAL "):
        name = "Fictional " + name[len("FICTIONAL ") :]
    return name or "Compliance Document"


def _draw_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        doc.leftMargin,
        0.45 * inch,
        "RouteWise AI — Shipping Question & Answer Report",
    )
    canvas.drawRightString(
        letter[0] - doc.rightMargin,
        0.45 * inch,
        f"Page {doc.page}",
    )
    canvas.restoreState()


def generate_qa_pdf_report(
    run: PdfQaRunResponse,
    tenant_id: str,
    user_id: str,
) -> bytes:
    """Render a clean, non-technical ReportLab PDF report from a `PdfQaRunResponse`."""
    del user_id  # Kept in signature for caller compatibility; intentionally omitted from PDF
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.75 * inch,
        title="RouteWise AI — Shipping Question & Answer Report",
        author="RouteWise AI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RwTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "RwSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    notice_style = ParagraphStyle(
        "RwNotice",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#475569"),
        backColor=colors.HexColor("#F8FAFC"),
        borderPadding=6,
        spaceAfter=14,
    )
    question_style = ParagraphStyle(
        "RwQuestion",
        parent=styles["Heading3"],
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    answer_style = ParagraphStyle(
        "RwAnswer",
        parent=styles["Normal"],
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )
    source_style = ParagraphStyle(
        "RwSource",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=6,
    )

    story: list = [
        Paragraph("RouteWise AI", title_style),
        Paragraph("Shipping Question &amp; Answer Report", subtitle_style),
        Paragraph(
            "Note: This report uses fictional sample shipment records and compliance documents "
            "for demonstration purposes and is not real-world regulatory or legal advice.",
            notice_style,
        ),
        HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#CBD5E1")),
        Spacer(1, 6),
    ]

    if not run.items:
        story.append(
            Paragraph(
                "No questions were found in the uploaded document.",
                answer_style,
            )
        )
    else:
        for item in run.items:
            # Validate every answer through output guardrails before rendering the PDF
            guard = check_output(item.answer, tenant_id=tenant_id)
            if guard.blocked:
                safe_answer = (
                    "This response could not be included because it did not pass safety checks."
                )
            elif item.status == "blocked":
                if item.hitl_review_id:
                    safe_answer = guard.safe_text
                else:
                    safe_answer = (
                        "No. This application provides read-only access to shipment records and "
                        "cannot modify records or perform restricted actions."
                    )
            else:
                safe_answer = guard.safe_text

            story.append(
                Paragraph(
                    f"<b>Question {item.index}:</b> {_safe_xml(item.question)}",
                    question_style,
                )
            )
            story.append(
                Paragraph(
                    f"<b>Answer:</b> {_safe_xml(safe_answer)}",
                    answer_style,
                )
            )

            if item.citations and not guard.blocked and item.status != "blocked":
                seen: set[tuple[str, int]] = set()
                source_parts: list[str] = []
                for c in item.citations:
                    key = (c.document_name, int(c.page_number))
                    if key in seen:
                        continue
                    seen.add(key)
                    source_parts.append(
                        f"{_safe_xml(_format_source_name(c.document_name))}, page {int(c.page_number)}"
                    )
                if source_parts:
                    label = "Source" if len(source_parts) == 1 else "Sources"
                    story.append(
                        Paragraph(
                            f"<b>{label}:</b> {'; '.join(source_parts)}.",
                            source_style,
                        )
                    )

            story.append(Spacer(1, 4))
            story.append(
                HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#E2E8F0"))
            )

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buf.getvalue()
