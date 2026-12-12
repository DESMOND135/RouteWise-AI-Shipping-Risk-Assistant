"""Compliance RAG retrieval tool returning grounded passages and page citations."""

from __future__ import annotations

from typing import Any

from routewise.rag.retriever import ComplianceRetriever


class ComplianceRAGTool:
    """Queries indexed fictional compliance PDFs using hybrid search + reranking."""

    name = "compliance_rag_tool"
    description = (
        "Search fictional maritime dairy cold-chain compliance PDFs (temperature bands, "
        "excursion/quarantine rules, veterinary certificate holds, reefer failure & storm "
        "contingency SOPs) and return grounded excerpts with document name and page citations."
    )

    def __init__(self, retriever: ComplianceRetriever) -> None:
        self.retriever = retriever

    def run(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        result = self.retriever.retrieve(query=query, top_k=top_k)
        return {
            "has_sufficient_evidence": result.has_sufficient_evidence,
            "top_score": result.top_score,
            "reranker_used": result.reranker_used,
            "citations": [c.model_dump() for c in result.citations],
            "context_text": result.context_text,
            "passages": [
                {
                    "document_name": h.chunk.document_name,
                    "page_number": h.chunk.page_number,
                    "score": round(h.rerank_score, 4),
                    "text": h.chunk.text,
                }
                for h in result.hits
            ],
            "message": (
                f"Retrieved {len(result.citations)} compliance passage(s) (top_score={result.top_score:.2f})."
                if result.has_sufficient_evidence
                else "Retrieved compliance documents do not contain sufficient information to answer this query."
            ),
            "is_mock": False,
        }
