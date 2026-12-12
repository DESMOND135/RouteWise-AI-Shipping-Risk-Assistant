"""FastAPI application factory and endpoints (JSON + true SSE token streaming).

Server-Sent Events (SSE) & Output Guardrails Note:
- `POST /api/v1/chat/stream` streams Server-Sent Events (`status`, `tool_trace`,
  `chunk`, `complete`) as tokens arrive from the LLM via `ChatOpenAI.stream()`
  (or progressive chunks in offline demo mode).
- Output guardrails operate in two layers during streaming:
  1. Per-chunk PII/secret redaction runs before each SSE `chunk` event is yielded.
  2. Full-answer output checks (`check_output`) run after the complete response is
     assembled, and the final `complete` event delivers the authoritative verified
     text so cross-chunk safety/redaction rules are still enforced.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from routewise import __version__
from routewise.api.dependencies import AppContainer, build_container
from routewise.config import Settings
from routewise.hitl.review_queue import ReviewAlreadyDecidedError, ReviewAuthorizationError
from routewise.observability.logging_config import get_logger
from routewise.schemas import (
    ChatRequest,
    ChatResponse,
    ComponentHealth,
    ConversationDetail,
    ConversationListItem,
    HealthResponse,
    HitlDecisionRequest,
    HitlReviewItem,
    HitlReviewStatusPublic,
    ShipmentInvalidateResponse,
)
from routewise.security.guardrails import validate_identifier

logger = get_logger("routewise.api.routes")


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def create_app(settings: Settings | None = None, auto_bootstrap: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = build_container(settings=settings, auto_bootstrap=auto_bootstrap)
        yield

    app = FastAPI(
        title="RouteWise AI — International Shipping Risk Assistant (Local Prototype)",
        version=__version__,
        description=(
            "Local prototype combining fictional shipment records, sample compliance RAG, "
            "mock/optional weather & web advisories, semantic caching, and a single-agent "
            "LangGraph orchestrator."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _container(request: Request) -> AppContainer:
        return request.app.state.container

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def generic_error_handler(_request: Request, exc: Exception):
        logger.error("Unhandled API exception (%s)", type(exc).__name__, extra={"error_type": type(exc).__name__})
        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    "An internal error occurred while processing your request. "
                    "Please check local server logs for details."
                )
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        c = _container(request)
        db_ok, db_msg = c.db.health_check()
        vs_ok, vs_msg = c.doc_store.health_check()
        cache_ok, cache_msg = c.semantic_cache.health_check()
        llm_ok, llm_msg = c.llm_gateway.health_check()

        components = {
            "database": ComponentHealth(
                status="ok" if db_ok else "degraded",
                backend=c.db.backend,
                details=db_msg,
            ),
            "vector_store": ComponentHealth(
                status="ok" if vs_ok else "degraded",
                backend=c.doc_store.backend_name,
                details=vs_msg,
            ),
            "semantic_cache": ComponentHealth(
                status="ok" if cache_ok else "degraded",
                backend=c.semantic_cache.backend_name,
                details=cache_msg,
            ),
            "llm_gateway": ComponentHealth(
                status="ok" if llm_ok else "degraded",
                backend=c.llm_gateway.provider,
                details=llm_msg,
            ),
            "langsmith": ComponentHealth(
                status="ok" if c.langsmith_enabled else "disabled",
                backend="langsmith",
                details="Enabled" if c.langsmith_enabled else "Disabled (optional)",
            ),
        }
        overall = "ok" if (db_ok and vs_ok and cache_ok and llm_ok) else "degraded"
        return HealthResponse(
            status=overall,
            version=__version__,
            mode=c.llm_gateway.effective_mode,
            timestamp_utc=datetime.now(timezone.utc),
            components=components,
        )

    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        c = _container(request)
        return await asyncio.to_thread(c.orchestrator.run, payload)

    @app.post("/api/v1/chat/stream", tags=["chat"])
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        c = _container(request)

        async def event_generator() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

            def _producer() -> None:
                try:
                    for event_name, data in c.orchestrator.run_stream(payload):
                        loop.call_soon_threadsafe(queue.put_nowait, (event_name, data))
                except ValueError as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", {"detail": str(exc)}))
                except Exception:
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        (
                            "error",
                            {"detail": "Unable to complete request safely. Check local backend logs."},
                        ),
                    )
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            producer_task = asyncio.create_task(asyncio.to_thread(_producer))
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    event_name, data = item
                    yield _sse_event(event_name, data)
            finally:
                await producer_task

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/conversations", response_model=list[ConversationListItem], tags=["conversations"])
    async def list_conversations(
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
        user_id: str = Query(default="alice-ops"),
    ) -> list[ConversationListItem]:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        u_id = validate_identifier(user_id, "user_id")
        items = c.conversation_repo.list_conversations(tenant_id=t_id, user_id=u_id)
        return [ConversationListItem(**i) for i in items]

    @app.get(
        "/api/v1/conversations/{conversation_id}",
        response_model=ConversationDetail,
        tags=["conversations"],
    )
    async def get_conversation(
        conversation_id: str,
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
        user_id: str = Query(default="alice-ops"),
    ) -> ConversationDetail:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        u_id = validate_identifier(user_id, "user_id")
        conv_id = validate_identifier(conversation_id, "conversation_id")
        detail = c.conversation_repo.get_conversation_detail(
            tenant_id=t_id, user_id=u_id, conversation_id=conv_id
        )
        if not detail:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found for this tenant and user.",
            )
        return ConversationDetail(**detail)

    @app.get("/api/v1/shipments", tags=["shipments"])
    async def list_shipments(
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
    ) -> dict:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        shipments = c.shipment_repo.list_for_tenant(tenant_id=t_id)
        return {
            "tenant_id": t_id,
            "is_fictional_sample": True,
            "count": len(shipments),
            "shipments": shipments,
        }

    @app.post(
        "/api/v1/shipments/{shipment_id}/invalidate-cache",
        response_model=ShipmentInvalidateResponse,
        tags=["cache"],
    )
    async def invalidate_shipment_cache(
        shipment_id: str,
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
    ) -> ShipmentInvalidateResponse:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        s_id = validate_identifier(shipment_id, "shipment_id")
        removed = c.semantic_cache.invalidate_by_shipment(tenant_id=t_id, shipment_id=s_id)
        return ShipmentInvalidateResponse(
            shipment_id=s_id.upper(),
            tenant_id=t_id,
            invalidated_cache_entries=removed,
            message=(
                f"Invalidated {removed} cached answer(s) referencing {s_id.upper()} "
                f"for tenant '{t_id}'. (Production extension: Debezium/PostgreSQL CDC.)"
            ),
        )

    @app.get("/api/v1/reviews", response_model=list[HitlReviewItem], tags=["hitl"])
    async def list_reviews(
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
    ) -> list[HitlReviewItem]:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        return c.hitl_queue.list_reviews(tenant_id=t_id)

    @app.get("/api/v1/reviews/simulated-emails", tags=["hitl"])
    async def list_simulated_review_emails(
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
    ) -> dict:
        """Local dev helper returning simulated reviewer emails when EMAIL_PROVIDER=simulated."""
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        if c.settings.email_provider != "simulated":
            return {"email_provider": c.settings.email_provider, "emails": []}
        all_emails = c.hitl_queue.notifier.list_simulated_emails(limit=25)
        scoped = [e for e in all_emails if e.get("tenant_id") == t_id]
        return {"email_provider": "simulated", "emails": scoped}

    @app.get(
        "/api/v1/reviews/{review_id}/status",
        response_model=HitlReviewStatusPublic,
        tags=["hitl"],
    )
    async def get_review_status(
        review_id: str,
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
    ) -> HitlReviewStatusPublic:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        r_id = validate_identifier(review_id, "review_id")
        pub = c.hitl_queue.get_public_status(tenant_id=t_id, review_id=r_id)
        if not pub:
            raise HTTPException(status_code=404, detail="Review item not found for this organization.")
        return pub

    @app.get(
        "/api/v1/reviews/{review_id}/inspect",
        response_model=HitlReviewItem,
        tags=["hitl"],
    )
    async def inspect_review_with_token(
        review_id: str,
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
        token: str = Query(default=""),
    ) -> HitlReviewItem:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        r_id = validate_identifier(review_id, "review_id")
        provided = request.headers.get("X-Reviewer-Token") or token
        try:
            item = c.hitl_queue.get_review_with_token(
                tenant_id=t_id, review_id=r_id, approval_token=provided
            )
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not item:
            raise HTTPException(status_code=404, detail="Review item not found for this organization.")
        return item

    @app.post("/api/v1/reviews/{review_id}/decision", response_model=HitlReviewItem, tags=["hitl"])
    async def decide_review(
        review_id: str,
        body: HitlDecisionRequest,
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
    ) -> HitlReviewItem:
        c = _container(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        r_id = validate_identifier(review_id, "review_id")
        try:
            updated = c.hitl_queue.record_decision(
                tenant_id=t_id,
                review_id=r_id,
                decision=body.decision,
                approval_token=body.approval_token,
                reviewer_note=body.reviewer_note,
            )
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ReviewAlreadyDecidedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="Review item not found for this organization.")
        return updated

    return app
