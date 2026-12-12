"""Tests for separated PDF ingestion, hybrid retrieval, citations, and insufficient evidence (dairy domain)."""

from __future__ import annotations

from routewise.rag.ingestion import extract_pdf_pages


def test_pdf_extraction_preserves_document_name_and_page_numbers(container):
    pdf = container.settings.compliance_docs_dir / "FICTIONAL_Maritime_Dairy_Cold_Chain_SOP_2026.pdf"
    assert pdf.exists()
    pages = extract_pdf_pages(pdf)
    assert len(pages) == 3
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert all(p.document_name == pdf.name for p in pages)
    assert "Pasteurized Whole Milk" in pages[0].text
    assert "TEMP_EXCURSION_WARNING" in pages[1].text


def test_hybrid_rag_retrieval_returns_accurate_citations(container):
    res = container.retriever.retrieve(
        "What storage temperature ranges apply to pasteurized whole milk, yoghurt, cheese, and frozen butter?"
    )
    assert res.has_sufficient_evidence is True
    assert len(res.citations) >= 1
    top = res.citations[0]
    assert top.document_name == "FICTIONAL_Maritime_Dairy_Cold_Chain_SOP_2026.pdf"
    assert top.page_number == 1


def test_rag_reports_insufficient_evidence_for_out_of_scope_query(container):
    res = container.retriever.retrieve(
        "What customs forms are required to export orbital space tourism rockets to Mars?"
    )
    assert res.has_sufficient_evidence is False
    assert res.citations == []
