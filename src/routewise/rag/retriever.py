"""Compliance RAG retrieval, reranking, and citation construction (QA-time flow).

Question-answering flow (separate from ingestion):
    query -> embed -> hybrid retrieve (dense + BM25) -> rerank -> threshold check
          -> return grounded passages + structured citations [document_name, p. X].

Reranking design:
- Default lightweight baseline: lexical term-coverage + exact dairy cold-chain code boost
  (e.g., HS 0401/0403/0405/0406 codes, HOLD_VET_CERT_MISSING, TEMP_EXCURSION_WARNING,
  REEFER_COMPRESSOR_FAULT, CRITICAL_TEMP_BREACH, PTI, UHT) so exact maritime dairy
  identifiers surface cleanly on CPU with zero downloads.
- Optional Cross-Encoder reranking: set `RAG_ENABLE_CROSS_ENCODER_RERANK=true` and
  install `sentence-transformers` to rerank candidates with a local cross-encoder.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.rag.embeddings import BaseEmbedder
from routewise.rag.vector_store import DocumentStore, SearchHit
from routewise.schemas import Citation

logger = get_logger("routewise.rag.retriever")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_CODE_RE = re.compile(
    r"\b(?:hs\s*\d{4}(?:\.\d{2})*|hold_[a-z_]+|temp_excursion_warning|"
    r"reefer_compressor_fault|critical_temp_breach|pti|uht|csv)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "to", "of", "in", "on", "at", "is", "are",
    "what", "which", "how", "when", "does", "do", "need", "needed", "required", "with",
    "about", "shipment", "shipping", "documents", "document", "compliance", "customs",
    "export", "import", "forms", "form", "paperwork", "rules", "rule", "policy",
}


@dataclass
class RetrievalResult:
    query: str
    hits: list[SearchHit] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    has_sufficient_evidence: bool = False
    top_score: float = 0.0
    reranker_used: str = "lightweight_lexical_code_reranker"
    context_text: str = ""


class ComplianceRetriever:
    """Hybrid retriever with optional cross-encoder reranking and sufficiency gating."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        store: DocumentStore,
        settings: Settings,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.settings = settings
        self._cross_encoder = None
        if settings.rag_enable_cross_encoder_rerank:
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(settings.rag_cross_encoder_model)
                logger.info("Loaded CrossEncoder reranker: %s", settings.rag_cross_encoder_model)
            except Exception as exc:
                logger.warning(
                    "Cross-encoder reranking enabled but unavailable (%s); using lightweight baseline.",
                    type(exc).__name__,
                )

    def _rerank(self, query: str, hits: list[SearchHit]) -> tuple[list[SearchHit], str]:
        if not hits:
            return hits, "none"

        if self._cross_encoder is not None:
            try:
                pairs = [(query, h.chunk.text) for h in hits]
                raw_scores = self._cross_encoder.predict(pairs)
                for h, score in zip(hits, raw_scores):
                    import math

                    h.rerank_score = 1.0 / (1.0 + math.exp(-float(score)))
                hits.sort(key=lambda x: x.rerank_score, reverse=True)
                return hits, f"cross_encoder:{self.settings.rag_cross_encoder_model}"
            except Exception as exc:
                logger.warning(
                    "Cross-encoder prediction failed (%s); falling back to lexical reranker.",
                    type(exc).__name__,
                    extra={"event": "reranker_fallback", "error_type": type(exc).__name__},
                )

        # Lightweight deterministic baseline reranker:
        # Blends hybrid score with non-stopword query term coverage + exact code matches.
        q_terms = {t for t in _TOKEN_RE.findall(query.lower()) if t not in _STOPWORDS and len(t) > 1}
        q_codes = {m.group(0).lower().replace(" ", "") for m in _CODE_RE.finditer(query)}

        for h in hits:
            doc_lower = h.chunk.text.lower()
            doc_terms = set(_TOKEN_RE.findall(doc_lower))
            coverage = len(q_terms & doc_terms) / max(len(q_terms), 1) if q_terms else 0.0
            code_bonus = 0.0
            if q_codes:
                matched_codes = sum(1 for c in q_codes if c in doc_lower.replace(" ", ""))
                code_bonus = 0.20 * (matched_codes / len(q_codes))
            h.rerank_score = min(1.0, 0.65 * h.hybrid_score + 0.35 * coverage + code_bonus)

        hits.sort(key=lambda x: x.rerank_score, reverse=True)
        return hits, "lightweight_lexical_code_reranker"

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: dict[str, object] | None = None,
    ) -> RetrievalResult:
        k = top_k or self.settings.rag_top_k
        try:
            q_vec = self.embedder.embed_query(query)
            search_kwargs: dict[str, object] = {
                "query_text": query,
                "query_vector": q_vec,
                "top_k": max(k * 2, 6),
                "alpha": self.settings.rag_hybrid_alpha,
            }
            if metadata_filter:
                search_kwargs["metadata_filter"] = metadata_filter
            candidates = self.store.hybrid_search(**search_kwargs)
        except Exception as exc:
            logger.error(
                "Vector store retrieval failed (%s); returning empty result for human review.",
                type(exc).__name__,
                extra={"event": "rag_retrieval_failed", "error_type": type(exc).__name__},
            )
            return RetrievalResult(
                query=query,
                hits=[],
                citations=[],
                has_sufficient_evidence=False,
                top_score=0.0,
                reranker_used="error_fallback",
                context_text="",
            )
        reranked, reranker_name = self._rerank(query, candidates)
        selected = reranked[:k]

        top_score = selected[0].rerank_score if selected else 0.0
        sufficient = bool(selected) and top_score >= self.settings.rag_min_relevance_score

        # Keep only hits above a reasonable floor once sufficiency is met
        floor = max(self.settings.rag_min_relevance_score * 0.75, 0.10)
        filtered = [h for h in selected if h.rerank_score >= floor] if sufficient else []

        citations = [
            Citation(
                document_name=h.chunk.document_name,
                page_number=h.chunk.page_number,
                score=round(h.rerank_score, 4),
                excerpt=h.chunk.text[:260].replace("\n", " ").strip(),
            )
            for h in filtered
        ]

        context_blocks = [
            f"[{h.chunk.document_name}, p. {h.chunk.page_number}] (score={h.rerank_score:.2f})\n{h.chunk.text}"
            for h in filtered
        ]

        return RetrievalResult(
            query=query,
            hits=filtered,
            citations=citations,
            has_sufficient_evidence=sufficient,
            top_score=round(top_score, 4),
            reranker_used=reranker_name,
            context_text="\n\n---\n\n".join(context_blocks),
        )
