"""Clean, business-friendly PDF Q&A report generator built with ReportLab.

Features:
- Embeds a Unicode-compatible TrueType font family (DejaVu Sans on Linux/Render,
  Arial / Segoe UI on Windows) so symbols like `°C`, `–`, `—`, `≥`, `≤`, and `•`
  render cleanly without black-square glyph corruption.
- Converts Markdown answers (headings, bold/italic, bullet/numbered lists, and
  Markdown pipe tables) into properly formatted ReportLab flowables and bordered
  wrapped tables.
- Technical metadata (SHA-256 hashes, run IDs, user/tenant IDs, extraction methods,
  tool names, and internal review IDs) remains in the database and logs—never in
  the downloadable PDF report.
- Validates every answer through `check_output()` output guardrails before rendering.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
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

_INTERNAL_ID_RE = re.compile(r"\(\s*(?:rev|pdfqa|qdoc|req|conv)-[a-z0-9]+\s*\)", re.IGNORECASE)
_INLINE_PDF_CITE_RE = re.compile(
    r"\s*\[[^\]]*?\.pdf[^\]]*?\]",
    re.IGNORECASE,
)
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_HEADING_RE = re.compile(r"^\s*(#{1,4})\s+(.+?)\s*$")
_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.+?)\s*$")
_ORDERED_RE = re.compile(r"^\s*(\d+[.)])\s+(.+?)\s*$")
_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")

_FONT_REGISTERED: tuple[str, str, str] | None = None


def _ensure_unicode_font() -> tuple[str, str, str]:
    """Register and return `(regular, bold, italic)` Unicode TrueType font names."""
    global _FONT_REGISTERED
    if _FONT_REGISTERED is not None:
        return _FONT_REGISTERED

    candidates = [
        (
            "RwUnicode",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
        ),
        (
            "RwUnicode",
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("C:/Windows/Fonts/ariali.ttf"),
            Path("C:/Windows/Fonts/arialbi.ttf"),
        ),
        (
            "RwUnicode",
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/segoeuib.ttf"),
            Path("C:/Windows/Fonts/segoeuii.ttf"),
            Path("C:/Windows/Fonts/segoeuiz.ttf"),
        ),
    ]

    for family, reg_p, bold_p, ital_p, bi_p in candidates:
        if reg_p.exists() and bold_p.exists():
            reg_name = family
            bold_name = f"{family}-Bold"
            ital_name = f"{family}-Italic" if ital_p.exists() else reg_name
            bi_name = f"{family}-BoldItalic" if bi_p.exists() else bold_name
            pdfmetrics.registerFont(TTFont(reg_name, str(reg_p)))
            pdfmetrics.registerFont(TTFont(bold_name, str(bold_p)))
            if ital_p.exists():
                pdfmetrics.registerFont(TTFont(ital_name, str(ital_p)))
            if bi_p.exists():
                pdfmetrics.registerFont(TTFont(bi_name, str(bi_p)))
            registerFontFamily(
                family,
                normal=reg_name,
                bold=bold_name,
                italic=ital_name,
                boldItalic=bi_name,
            )
            _FONT_REGISTERED = (reg_name, bold_name, ital_name)
            return _FONT_REGISTERED

    _FONT_REGISTERED = ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique")
    return _FONT_REGISTERED


def _normalize_unicode_text(text: str) -> str:
    """Clean invisible/narrow Unicode spaces and internal IDs before XML escaping."""
    cleaned = scrub_text(text or "")
    cleaned = _INTERNAL_ID_RE.sub("", cleaned)
    replacements = {
        "\u202f": " ",  # narrow no-break space (common in LLM outputs like "0.0\u202f°C")
        "\u00a0": " ",  # non-breaking space
        "\u2009": " ",  # thin space
        "\u200b": "",  # zero-width space
        "\u2011": "-",  # non-breaking hyphen
        "\ufeff": "",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return cleaned.strip()


def _inline_markdown_to_xml(text: str) -> str:
    """Escape XML safely and convert inline Markdown (**bold**, *italic*, `code`) to ReportLab markup."""
    escaped = escape(_normalize_unicode_text(text))
    # Bold: **text** or __text__
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"__(.+?)__", r"<b>\1</b>", escaped)
    # Inline code: `text`
    escaped = re.sub(r"`([^`]+)`", r"<b>\1</b>", escaped)
    # Italic: *text* (single asterisk not inside bold tags)
    escaped = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", escaped)
    # Strip any leftover stray Markdown asterisks around headings/tokens
    escaped = escaped.replace("**", "")
    return escaped


def _parse_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _build_pdf_table(
    rows: list[list[str]],
    doc_width: float,
    header_style: ParagraphStyle,
    cell_style: ParagraphStyle,
) -> Table:
    num_cols = max(len(r) for r in rows)
    normalized_rows = [r + [""] * (num_cols - len(r)) for r in rows]

    # Compute proportional column widths from average/max cell lengths with sensible min width
    col_weights = []
    for c_idx in range(num_cols):
        lengths = [len(_normalize_unicode_text(r[c_idx])) for r in normalized_rows]
        weight = max(10, min(48, max(lengths) if lengths else 12))
        col_weights.append(weight)
    total_weight = sum(col_weights) or 1
    col_widths = [doc_width * (w / total_weight) for w in col_weights]

    table_data: list[list[Paragraph]] = []
    for r_idx, row in enumerate(normalized_rows):
        style = header_style if r_idx == 0 else cell_style
        table_data.append(
            [Paragraph(_inline_markdown_to_xml(cell), style) for cell in row]
        )

    tbl = Table(table_data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _markdown_to_flowables(
    markdown_text: str,
    doc_width: float,
    styles: dict[str, ParagraphStyle],
    strip_inline_pdf_cites: bool = False,
) -> list:
    """Convert Markdown text (paragraphs, headings, lists, pipe tables) to ReportLab flowables."""
    cleaned = _normalize_unicode_text(markdown_text)
    if strip_inline_pdf_cites:
        cleaned = _INLINE_PDF_CITE_RE.sub("", cleaned)

    lines = cleaned.splitlines()
    flowables: list = []
    para_buf: list[str] = []
    i = 0

    def _flush_para() -> None:
        nonlocal para_buf
        if para_buf:
            joined = " ".join(part.strip() for part in para_buf if part.strip())
            if joined:
                flowables.append(Paragraph(_inline_markdown_to_xml(joined), styles["answer"]))
            para_buf = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            _flush_para()
            i += 1
            continue

        # Markdown pipe table: header row followed by |---|---| separator
        if (
            "|" in stripped
            and i + 1 < len(lines)
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            _flush_para()
            table_rows = [_parse_pipe_row(stripped)]
            i += 2  # skip separator row
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                table_rows.append(_parse_pipe_row(lines[i]))
                i += 1
            flowables.append(Spacer(1, 3))
            flowables.append(
                _build_pdf_table(
                    table_rows,
                    doc_width=doc_width,
                    header_style=styles["table_header"],
                    cell_style=styles["table_cell"],
                )
            )
            flowables.append(Spacer(1, 6))
            continue

        if _HR_RE.match(stripped):
            _flush_para()
            flowables.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#E2E8F0")))
            flowables.append(Spacer(1, 4))
            i += 1
            continue

        h_match = _HEADING_RE.match(stripped)
        if h_match:
            _flush_para()
            flowables.append(
                Paragraph(_inline_markdown_to_xml(h_match.group(2)), styles["subheading"])
            )
            i += 1
            continue

        b_match = _BULLET_RE.match(stripped)
        if b_match:
            _flush_para()
            flowables.append(
                Paragraph(
                    f"• {_inline_markdown_to_xml(b_match.group(1))}",
                    styles["bullet"],
                )
            )
            i += 1
            continue

        o_match = _ORDERED_RE.match(stripped)
        if o_match:
            _flush_para()
            flowables.append(
                Paragraph(
                    f"<b>{escape(o_match.group(1))}</b> {_inline_markdown_to_xml(o_match.group(2))}",
                    styles["bullet"],
                )
            )
            i += 1
            continue

        para_buf.append(stripped)
        i += 1

    _flush_para()
    return flowables


def _format_source_name(document_name: str) -> str:
    """Turn a filename like `FICTIONAL_Maritime_Dairy_Cold_Chain_SOP_2026.pdf` into a readable title."""
    name = re.sub(r"\.pdf$", "", (document_name or "").strip(), flags=re.IGNORECASE)
    name = name.replace("_", " ").strip()
    if name.upper().startswith("FICTIONAL "):
        name = "Fictional " + name[len("FICTIONAL ") :]
    return name or "Compliance Document"


def _draw_page_footer(canvas, doc) -> None:
    font_reg, _, _ = _ensure_unicode_font()
    canvas.saveState()
    canvas.setFont(font_reg, 8)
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
    """Render a clean, Unicode-safe, Markdown-formatted ReportLab PDF report."""
    del user_id  # Intentionally omitted from the user-facing PDF report
    font_reg, font_bold, _ = _ensure_unicode_font()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="RouteWise AI — Shipping Question & Answer Report",
        author="RouteWise AI",
    )

    base = getSampleStyleSheet()
    styles: dict[str, ParagraphStyle] = {
        "title": ParagraphStyle(
            "RwTitle",
            parent=base["Heading1"],
            fontName=font_bold,
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "RwSubtitle",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#475569"),
            spaceAfter=10,
        ),
        "notice": ParagraphStyle(
            "RwNotice",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#475569"),
            backColor=colors.HexColor("#F8FAFC"),
            borderPadding=6,
            spaceAfter=12,
        ),
        "question": ParagraphStyle(
            "RwQuestion",
            parent=base["Heading3"],
            fontName=font_bold,
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=10,
            spaceAfter=5,
        ),
        "subheading": ParagraphStyle(
            "RwSubheading",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#1E293B"),
            spaceBefore=5,
            spaceAfter=3,
        ),
        "answer": ParagraphStyle(
            "RwAnswer",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=9.8,
            leading=14.2,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "RwBullet",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=9.6,
            leading=13.8,
            leftIndent=14,
            firstLineIndent=-8,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=3,
        ),
        "table_header": ParagraphStyle(
            "RwTableHeader",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=8.8,
            leading=11.5,
            textColor=colors.HexColor("#0F172A"),
        ),
        "table_cell": ParagraphStyle(
            "RwTableCell",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=8.6,
            leading=11.5,
            textColor=colors.HexColor("#1E293B"),
        ),
        "source": ParagraphStyle(
            "RwSource",
            parent=base["Normal"],
            fontName=font_reg,
            fontSize=8.8,
            leading=12.5,
            textColor=colors.HexColor("#475569"),
            spaceBefore=3,
            spaceAfter=6,
        ),
    }

    story: list = [
        Paragraph("RouteWise AI", styles["title"]),
        Paragraph("Shipping Question &amp; Answer Report", styles["subtitle"]),
        Paragraph(
            "Note: This report uses fictional sample shipment records and compliance documents "
            "for demonstration purposes and is not real-world regulatory or legal advice.",
            styles["notice"],
        ),
        HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#CBD5E1")),
        Spacer(1, 6),
    ]

    if not run.items:
        story.append(
            Paragraph("No questions were found in the uploaded document.", styles["answer"])
        )
    else:
        for item in run.items:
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
                    f"Question {item.index}: {_inline_markdown_to_xml(item.question)}",
                    styles["question"],
                )
            )

            has_citations = bool(item.citations) and not guard.blocked and item.status != "blocked"
            answer_flowables = _markdown_to_flowables(
                safe_answer,
                doc_width=doc.width,
                styles=styles,
                strip_inline_pdf_cites=has_citations,
            )
            if answer_flowables:
                story.extend(answer_flowables)
            else:
                story.append(Paragraph("No answer available.", styles["answer"]))

            if has_citations:
                pages_by_doc: dict[str, list[int]] = {}
                for c in item.citations:
                    title = _format_source_name(c.document_name)
                    pg = int(c.page_number)
                    pages_by_doc.setdefault(title, [])
                    if pg not in pages_by_doc[title]:
                        pages_by_doc[title].append(pg)
                source_parts: list[str] = []
                for title, pages in pages_by_doc.items():
                    sorted_pages = sorted(pages)
                    if len(sorted_pages) == 1:
                        source_parts.append(f"{escape(title)}, page {sorted_pages[0]}")
                    else:
                        pg_list = ", ".join(str(p) for p in sorted_pages)
                        source_parts.append(f"{escape(title)}, pages {pg_list}")
                if source_parts:
                    label = "Source" if len(source_parts) == 1 else "Sources"
                    story.append(
                        Paragraph(
                            f"<b>{label}:</b> {'; '.join(source_parts)}.",
                            styles["source"],
                        )
                    )

            story.append(Spacer(1, 6))
            story.append(
                HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#E2E8F0"))
            )

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buf.getvalue()
