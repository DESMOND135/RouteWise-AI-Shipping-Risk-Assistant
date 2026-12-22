"""Downloadable PDF Q&A report generator built with ReportLab.

Security notes:
- All untrusted text (filenames, extracted questions, answers, citations) is scrubbed via
  `scrub_text()` and XML-escaped via `xml.sax.saxutils.escape()` before passing into
  ReportLab `Paragraph` markup so malicious PDF text cannot inject XML tags or crash rendering.
"""

from __future__ import annotations

import io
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
    Table,
    TableStyle,
)

from routewise.observability.logging_config import scrub_text
from routewise.schemas import PdfQaRunResponse
from routewise.security.guardrails import check_output


def _safe_xml(text: str) -> str:
    """Scrub secrets/PII, escape XML entities, and convert newlines to `<br/>`."""
    cleaned = scrub_text(text or "")
    escaped = escape(cleaned)
    return escaped.replace("\r\n", "\n").replace("\n", "<br/>")


def _draw_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        doc.leftMargin,
        0.45 * inch,
        "RouteWise AI — Maritime Dairy Cold-Chain Risk Assistant (Fictional Sample Data)",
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
    """Render a `PdfQaRunResponse` into a clean, downloadable ReportLab PDF document."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"RouteWise AI Q&A Report — {run.filename}",
        author="RouteWise AI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RwTitle",
        parent=styles["Heading1"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "RwSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    notice_style = ParagraphStyle(
        "RwNotice",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#7C2D12"),
        backColor=colors.HexColor("#FFF7ED"),
        borderPadding=6,
        spaceAfter=12,
    )
    q_header_style = ParagraphStyle(
        "RwQuestionHeader",
        parent=styles["Heading3"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "RwBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "RwMeta",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=4,
    )

    story: list = []

    story.append(Paragraph("RouteWise AI — PDF Question &amp; Answer Report", title_style))
    story.append(
        Paragraph(
            "Maritime Dairy Cold-Chain Shipping Risk Assistant",
            subtitle_style,
        )
    )

    # Metadata summary table
    meta_rows = [
        ["Source Document", _safe_xml(run.filename)],
        ["Document SHA-256", _safe_xml(run.sha256_hash)],
        ["Generated Date (UTC)", _safe_xml(run.generated_at_utc)],
        ["Run ID", _safe_xml(run.run_id)],
        ["Requested By", _safe_xml(f"{user_id} ({tenant_id})")],
        [
            "Extraction & Reuse",
            _safe_xml(
                f"{run.extraction_method} | {run.page_count} page(s) | "
                f"Duplicate reused: {'Yes' if run.duplicate_reused else 'No'}"
            ),
        ],
        [
            "Summary",
            _safe_xml(
                f"{run.total_questions} question(s) — "
                f"{run.answered_count} answered, {run.pending_review_count} pending review, "
                f"{run.blocked_count} blocked, {run.error_count} error(s)"
            ),
        ],
    ]
    meta_table_data = [
        [
            Paragraph(f"<b>{k}</b>", meta_style),
            Paragraph(v, meta_style),
        ]
        for k, v in meta_rows
    ]
    meta_table = Table(meta_table_data, colWidths=[1.65 * inch, 5.35 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph(f"<b>Notice:</b> {_safe_xml(run.notice)}", notice_style))

    if run.warnings:
        warn_text = "<br/>".join(f"• {_safe_xml(w)}" for w in run.warnings)
        story.append(Paragraph(f"<b>Processing Notes:</b><br/>{warn_text}", meta_style))
        story.append(Spacer(1, 6))

    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#CBD5E1")))
    story.append(Spacer(1, 6))

    if not run.items:
        story.append(
            Paragraph(
                "No questions were extracted from the uploaded PDF document.",
                body_style,
            )
        )
    else:
        for item in run.items:
            # Validate every answer through output guardrails immediately before PDF generation
            guard = check_output(item.answer, tenant_id=tenant_id)
            safe_answer = guard.safe_text
            status_label = (
                "BLOCKED BY OUTPUT GUARDRAIL"
                if guard.blocked
                else item.status.replace("_", " ").upper()
            )
            story.append(
                Paragraph(
                    f"Question {item.index} [{_safe_xml(status_label)}]: {_safe_xml(item.question)}",
                    q_header_style,
                )
            )
            story.append(Paragraph(f"<b>Answer:</b><br/>{_safe_xml(safe_answer)}", body_style))

            if item.data_freshness:
                story.append(
                    Paragraph(
                        f"<b>Data Freshness:</b> {_safe_xml(item.data_freshness)}",
                        meta_style,
                    )
                )

            if item.citations:
                seen: set[tuple[str, int]] = set()
                source_lines: list[str] = []
                for c in item.citations:
                    key = (c.document_name, int(c.page_number))
                    if key in seen:
                        continue
                    seen.add(key)
                    source_lines.append(
                        f"• {_safe_xml(c.document_name)} (Page {int(c.page_number)})"
                    )
                if source_lines:
                    story.append(
                        Paragraph(
                            "<b>Sources:</b><br/>" + "<br/>".join(source_lines),
                            meta_style,
                        )
                    )
            else:
                story.append(Paragraph("<b>Sources:</b> None cited", meta_style))

            story.append(Spacer(1, 4))
            story.append(
                HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#E2E8F0"))
            )

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buf.getvalue()
