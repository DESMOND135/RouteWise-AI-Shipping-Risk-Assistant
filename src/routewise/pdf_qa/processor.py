"""Agentic PDF Q&A processor using the existing LangGraph orchestrator with bounded concurrency.

Key guarantees:
- Duplicate PDF detection via SHA-256 is scoped strictly to `(tenant_id, user_id)`.
- Uploaded question PDFs are NEVER indexed into compliance knowledge (`compliance_chunks`).
- Every extracted question is treated as untrusted input and executed through
  `orchestrator.run(...)`, inheriting input/output guardrails, tenant/user-scoped
  semantic caching, read-only shipment access, execution budgets, and HITL escalation.
- Questions execute with bounded concurrency (`asyncio.Semaphore`) while preserving
  their exact original document order in the output and PDF report.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone

from routewise.agent.orchestrator import RouteWiseOrchestrator
from routewise.config import Settings
from routewise.hitl.review_queue import HitlReviewQueue
from routewise.observability.logging_config import get_logger, scrub_text
from routewise.pdf_qa.extractor import (
    compute_sha256_hex,
    extract_pdf_questions,
    validate_uploaded_pdf,
)
from routewise.pdf_qa.repository import PdfQaRepository
from routewise.schemas import ChatRequest, ChatResponse, PdfQaItem, PdfQaRunResponse

logger = get_logger("routewise.pdf_qa.processor")


def _describe_freshness(resp: ChatResponse, generated_at_utc: str) -> str:
    """Build a concise data-freshness summary preserving cache vs. live/mock provenance."""
    tools = [tc.tool_name for tc in resp.tool_calls]
    mock_tools = [tc.tool_name for tc in resp.tool_calls if tc.is_mock]

    if resp.cache_status == "HIT":
        sim = f" (similarity {resp.cache_similarity:.2f})" if resp.cache_similarity is not None else ""
        base = f"Cached answer{sim} — source-aware TTL enforced"
    else:
        base = f"Freshly generated at {generated_at_utc}"

    if mock_tools:
        base += f" | Mock/sample feed(s): {', '.join(sorted(set(mock_tools)))}"
    elif tools:
        base += f" | Tools: {', '.join(sorted(set(tools)))}"
    return base


class PdfQaProcessor:
    """Coordinates PDF validation, deduplication, extraction, and concurrent LangGraph Q&A."""

    def __init__(
        self,
        settings: Settings,
        orchestrator: RouteWiseOrchestrator,
        repository: PdfQaRepository,
    ) -> None:
        self.settings = settings
        self.orchestrator = orchestrator
        self.repository = repository

    async def process_pdf(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        file_bytes: bytes,
        tenant_id: str,
        user_id: str,
        bypass_cache: bool = False,
    ) -> PdfQaRunResponse:
        """Validate, deduplicate, extract, and answer all questions in an uploaded PDF."""
        safe_name = validate_uploaded_pdf(
            filename=filename,
            content_type=content_type,
            file_bytes=file_bytes,
            max_mb=self.settings.pdf_upload_max_mb,
        )
        sha256_hash = compute_sha256_hex(file_bytes)

        # 1. Duplicate detection strictly scoped to (tenant_id, user_id)
        existing_doc = await asyncio.to_thread(
            self.repository.find_document_by_hash,
            tenant_id,
            user_id,
            sha256_hash,
        )

        duplicate_reused = False
        if existing_doc is not None:
            duplicate_reused = True
            doc_id = existing_doc.doc_id
            page_count = existing_doc.page_count
            extraction_method = existing_doc.extraction_method
            questions = list(existing_doc.extracted_questions)
            warnings = list(existing_doc.warnings)
            logger.info(
                "Reusing previously extracted questions for duplicate PDF hash=%s (doc_id=%s).",
                sha256_hash[:12],
                doc_id,
                extra={"event": "pdf_qa_duplicate_reused", "doc_id": doc_id},
            )
        else:
            extracted = await asyncio.to_thread(
                extract_pdf_questions,
                filename=safe_name,
                content_type=content_type,
                file_bytes=file_bytes,
                max_mb=self.settings.pdf_upload_max_mb,
                max_pages=self.settings.pdf_upload_max_pages,
                max_questions=self.settings.pdf_qa_max_questions,
                enable_ocr_fallback=self.settings.pdf_qa_enable_ocr_fallback,
            )
            stored = await asyncio.to_thread(
                self.repository.save_document,
                tenant_id=tenant_id,
                user_id=user_id,
                filename=extracted.filename,
                sha256_hash=extracted.sha256_hash,
                file_size_bytes=extracted.file_size_bytes,
                page_count=extracted.page_count,
                extraction_method=extracted.extraction_method,
                extracted_questions=extracted.questions,
                warnings=extracted.warnings,
            )
            doc_id = stored.doc_id
            page_count = stored.page_count
            extraction_method = stored.extraction_method
            questions = list(stored.extracted_questions)
            warnings = list(stored.warnings)

        # 2. Process each question via existing LangGraph orchestrator with controlled concurrency
        sem = asyncio.Semaphore(max(1, int(self.settings.pdf_qa_max_concurrency)))
        generated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        async def _answer_one(idx_1based: int, question_text: str) -> PdfQaItem:
            async with sem:
                try:
                    req = ChatRequest(
                        message=question_text,
                        conversation_id=None,
                        user_id=user_id,
                        tenant_id=tenant_id,
                        bypass_cache=bypass_cache,
                    )
                    resp: ChatResponse = await asyncio.to_thread(self.orchestrator.run, req)
                except Exception as exc:
                    logger.warning(
                        "PDF Q&A question #%d failed (%s).",
                        idx_1based,
                        type(exc).__name__,
                        extra={"event": "pdf_qa_question_error", "index": idx_1based},
                    )
                    return PdfQaItem(
                        index=idx_1based,
                        question=question_text,
                        answer=(
                            "Unable to answer this question right now due to an internal "
                            "processing error. Please try again later."
                        ),
                        status="error",
                        data_freshness=f"Failed at {generated_at_utc}",
                        error=type(exc).__name__,
                    )

                freshness = _describe_freshness(resp, generated_at_utc)
                tools_used = [tc.tool_name for tc in resp.tool_calls]
                guardrail_flags = list(resp.guardrails.input_flags) + list(
                    resp.guardrails.output_flags
                )

                # Untrusted input blocked by input guardrail
                if not resp.guardrails.input_allowed:
                    return PdfQaItem(
                        index=idx_1based,
                        question=question_text,
                        answer=scrub_text(resp.answer),
                        status="blocked",
                        citations=[],
                        cache_status=resp.cache_status,
                        cache_similarity=resp.cache_similarity,
                        data_freshness=freshness,
                        tools_used=tools_used,
                        guardrail_flags=guardrail_flags,
                        latency_ms=resp.latency_ms,
                    )

                # HITL review required: never expose unapproved draft answer; use plain business wording
                if resp.hitl.requires_review and resp.hitl.review_id:
                    reasons_str = "; ".join(resp.hitl.reasons) if resp.hitl.reasons else "risk policy"
                    pending_msg = (
                        f"This answer requires human review before release ({reasons_str}). "
                        "A reviewer must approve it before it can be shared."
                    )
                    return PdfQaItem(
                        index=idx_1based,
                        question=question_text,
                        answer=pending_msg,
                        status="pending_review",
                        citations=list(resp.citations),
                        cache_status=resp.cache_status,
                        cache_similarity=resp.cache_similarity,
                        data_freshness=freshness,
                        tools_used=tools_used,
                        guardrail_flags=guardrail_flags,
                        hitl_review_id=resp.hitl.review_id,
                        latency_ms=resp.latency_ms,
                    )

                return PdfQaItem(
                    index=idx_1based,
                    question=question_text,
                    answer=scrub_text(resp.answer),
                    status="answered",
                    citations=list(resp.citations),
                    cache_status=resp.cache_status,
                    cache_similarity=resp.cache_similarity,
                    data_freshness=freshness,
                    tools_used=tools_used,
                    guardrail_flags=guardrail_flags,
                    latency_ms=resp.latency_ms,
                )

        # asyncio.gather preserves exact original input order
        items: list[PdfQaItem] = list(
            await asyncio.gather(
                *(_answer_one(idx, q) for idx, q in enumerate(questions, start=1))
            )
        )
        items.sort(key=lambda it: it.index)

        run_id = f"pdfqa-{uuid.uuid4().hex[:12]}"
        run = PdfQaRunResponse(
            run_id=run_id,
            doc_id=doc_id,
            filename=safe_name,
            sha256_hash=sha256_hash,
            file_size_bytes=len(file_bytes),
            page_count=page_count,
            extraction_method=extraction_method,
            duplicate_reused=duplicate_reused,
            total_questions=len(items),
            answered_count=sum(1 for it in items if it.status == "answered"),
            blocked_count=sum(1 for it in items if it.status == "blocked"),
            pending_review_count=sum(1 for it in items if it.status == "pending_review"),
            error_count=sum(1 for it in items if it.status == "error"),
            warnings=warnings,
            items=items,
            generated_at_utc=generated_at_utc,
            report_download_path=f"/api/v1/pdf-qa/runs/{run_id}/report",
        )

        await asyncio.to_thread(self.repository.save_run, run, tenant_id, user_id)
        return run


def hydrate_hitl_statuses(
    run: PdfQaRunResponse,
    tenant_id: str,
    user_id: str,
    hitl_queue: HitlReviewQueue,
) -> PdfQaRunResponse:
    """Sync PDF Q&A items with live HITL approval/rejection decisions so updated PDFs release approved answers."""
    if not any(it.hitl_review_id for it in run.items):
        return run

    updated_items: list[PdfQaItem] = []
    for item in run.items:
        if not item.hitl_review_id:
            updated_items.append(item)
            continue

        live = hitl_queue.get_public_status(
            tenant_id=tenant_id,
            review_id=item.hitl_review_id,
            requesting_user_id=user_id,
        )
        if live is None:
            updated_items.append(item)
            continue

        if live.status == "APPROVED" and live.approved_answer:
            approved_text = scrub_text(live.approved_answer)
            updated_items.append(
                item.model_copy(
                    update={
                        "status": "answered",
                        "answer": approved_text,
                    }
                )
            )
        elif live.status == "REJECTED":
            note_suffix = f" Reviewer note: {live.reviewer_note}" if live.reviewer_note else ""
            updated_items.append(
                item.model_copy(
                    update={
                        "status": "blocked",
                        "answer": (
                            "This response was rejected during human review and cannot be released."
                            + note_suffix
                        ),
                    }
                )
            )
        else:
            updated_items.append(item)

    return run.model_copy(
        update={
            "items": updated_items,
            "answered_count": sum(1 for it in updated_items if it.status == "answered"),
            "blocked_count": sum(1 for it in updated_items if it.status == "blocked"),
            "pending_review_count": sum(1 for it in updated_items if it.status == "pending_review"),
            "error_count": sum(1 for it in updated_items if it.status == "error"),
        }
    )
