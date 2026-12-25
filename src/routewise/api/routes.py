"""FastAPI application factory and endpoints (HS256 JWT auth, JSON & SSE streaming, protected metrics).

Authentication & Isolation Design:
- `POST /api/v1/auth/login` verifies salted PBKDF2-HMAC-SHA256 password hashes in `local_users`
  and issues a signed HS256 JWT. Logout records the token `jti` in `revoked_tokens`.
- All chat, conversation, shipment, cache-invalidation, and review endpoints verify
  `Authorization: Bearer <token>` (or `X-Session-Token`) server-side and derive
  `(tenant_id, user_id, role)` from the verified JWT — ignoring any user_id or tenant_id
  supplied in the request body or query parameters.
- Cross-user conversation access attempts return `HTTP 403 Forbidden`, and reviewer/admin
  endpoints require `role in ("admin", "reviewer")`.
- Note: Suitable for single-team and demonstration deployments; lacks enterprise SSO/MFA
  and login rate limiting.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from routewise import __version__
from routewise.agent.clarification import ClarificationAccessError, ClarificationStateError
from routewise.api.dependencies import AppContainer, build_container
from routewise.api.traffic import LoadShedError
from routewise.auth.local_auth import (
    AuthSession,
    InvalidCredentialsError,
    SessionAuthenticationError,
)
from routewise.config import Settings
from routewise.hitl.review_queue import ReviewAlreadyDecidedError, ReviewAuthorizationError
from routewise.observability.logging_config import get_logger, scrub_text
from routewise.observability.metrics import (
    record_http_request,
    record_load_shed,
    render_prometheus_text,
)
from routewise.pdf_qa.extractor import PdfExtractionError, PdfValidationError
from routewise.pdf_qa.processor import hydrate_hitl_statuses
from routewise.pdf_qa.report_generator import generate_qa_pdf_report
from routewise.pdf_qa.repository import PdfQaAccessError
from routewise.schemas import (
    AuthUserResponse,
    ChatRequest,
    ChatResponse,
    ClarificationPrompt,
    ClarificationResumeRequest,
    ComponentHealth,
    ConversationDetail,
    ConversationListItem,
    HealthResponse,
    HitlAdminDecisionRequest,
    HitlDecisionRequest,
    HitlReviewItem,
    HitlReviewStatusPublic,
    LoginRequest,
    LoginResponse,
    PdfQaBatchResponse,
    PdfQaRunResponse,
    PdfQaRunSummary,
    ShipmentInvalidateResponse,
)
from routewise.security.guardrails import validate_identifier
from routewise.storage.conversation_repo import ConversationAccessError

logger = get_logger("routewise.api.routes")


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _extract_session_token(request: Request) -> str | None:
    auth_hdr = request.headers.get("Authorization") or ""
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    x_tok = request.headers.get("X-Session-Token")
    return x_tok.strip() if x_tok else None


def create_app(settings: Settings | None = None, auto_bootstrap: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = build_container(settings=settings, auto_bootstrap=auto_bootstrap)
        app.state.container = container
        container.metrics_pusher.start()
        try:
            yield
        finally:
            container.metrics_pusher.stop()
            container.event_logger.stop()
            container.checkpointer.close()
            container.db.dispose()

    app = FastAPI(
        title="RouteWise AI — Maritime Dairy Cold-Chain Shipping Risk Assistant",
        version=__version__,
        description=(
            "Online maritime dairy cold-chain shipping risk assistant combining "
            "fictional dairy shipment records, fictional cold-chain compliance RAG, "
            "mock/optional marine weather & web advisories, HS256 JWT authentication, "
            "semantic caching, and a single-agent LangGraph orchestrator."
        ),
        lifespan=lifespan,
    )

    cfg_for_cors = settings or Settings()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg_for_cors.parsed_cors_origins(),
        allow_origin_regex=cfg_for_cors.cors_allow_origin_regex or None,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _container(request: Request) -> AppContainer:
        return request.app.state.container

    def _route_template(request: Request) -> str:
        route_obj = request.scope.get("route")
        return getattr(route_obj, "path", None) or request.url.path or "/unmatched"

    def _request_id(request: Request) -> str:
        rid = getattr(request.state, "request_id", None)
        if not rid:
            rid = f"http-{uuid.uuid4().hex[:10]}"
            request.state.request_id = rid
        return str(rid)

    @app.middleware("http")
    async def prometheus_http_metrics_middleware(request: Request, call_next):
        _request_id(request)
        t0 = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            route_obj = request.scope.get("route")
            route_template = getattr(route_obj, "path", None) or "/unmatched"
            record_http_request(
                method=request.method,
                route=route_template,
                status_code=status_code,
                duration_seconds=time.perf_counter() - t0,
            )

    def _require_verified_session(
        request: Request,
        fallback_tenant: str | None = None,
        fallback_user: str | None = None,
    ) -> tuple[str, str]:
        """Return authoritative `(tenant_id, user_id)` from the server-side session.

        When a session token is provided, or when `local_auth_required=True` (default),
        the backend ALWAYS verifies the token against `local_sessions` and IGNORES any
        frontend-supplied `user_id` or `tenant_id`.
        """
        c = _container(request)
        token = _extract_session_token(request)
        if token or c.settings.local_auth_required:
            sess: AuthSession = c.auth_service.verify_session(token)
            return sess.tenant_id, sess.username
        # Legacy test-only fallback when local_auth_required is explicitly disabled
        t_id = validate_identifier(fallback_tenant or "tenant-acme", "tenant_id")
        u_id = validate_identifier(fallback_user or "user1", "user_id")
        return t_id, u_id

    def _require_reviewer_session(request: Request) -> AuthSession:
        """Require an authenticated JWT session with `admin` or `reviewer` role."""
        c = _container(request)
        token = _extract_session_token(request)
        sess: AuthSession = c.auth_service.verify_session(token)
        if sess.role not in ("admin", "reviewer"):
            c.event_logger.record(
                event_category="auth",
                event_type="auth_forbidden",
                severity="WARNING",
                request_id=_request_id(request),
                tenant_id=sess.tenant_id,
                user_id=sess.username,
                message=f"Forbidden reviewer/admin access attempt by role='{sess.role}'.",
                details={"route": _route_template(request), "http_status": 403, "role": sess.role},
                emit_to_stdout=True,
            )
            raise HTTPException(
                status_code=403,
                detail="Access denied: administrator or reviewer authorization is required.",
            )
        return sess

    def _require_admin_session(request: Request) -> AuthSession:
        """Require an authenticated JWT session strictly with `admin` role."""
        c = _container(request)
        token = _extract_session_token(request)
        sess: AuthSession = c.auth_service.verify_session(token)
        if sess.role != "admin":
            c.event_logger.record(
                event_category="auth",
                event_type="auth_forbidden",
                severity="WARNING",
                request_id=_request_id(request),
                tenant_id=sess.tenant_id,
                user_id=sess.username,
                message=f"Forbidden administrator-only access attempt by role='{sess.role}'.",
                details={"route": _route_template(request), "http_status": 403, "role": sess.role},
                emit_to_stdout=True,
            )
            raise HTTPException(
                status_code=403,
                detail="Access denied: administrator authorization is required.",
            )
        return sess

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        safe_detail = scrub_text(str(exc))
        try:
            _container(request).event_logger.record(
                event_category="api",
                event_type="api_validation_error",
                severity="WARNING",
                request_id=_request_id(request),
                message=f"Validation error on {_route_template(request)}: {safe_detail[:180]}",
                details={"route": _route_template(request), "http_status": 400},
                emit_to_stdout=True,
            )
        except Exception:
            pass
        return JSONResponse(status_code=400, content={"detail": safe_detail})

    @app.exception_handler(InvalidCredentialsError)
    async def invalid_creds_handler(_request: Request, exc: InvalidCredentialsError):
        return JSONResponse(status_code=401, content={"detail": scrub_text(str(exc))})

    @app.exception_handler(SessionAuthenticationError)
    async def session_auth_handler(request: Request, exc: SessionAuthenticationError):
        safe_detail = scrub_text(str(exc))
        try:
            _container(request).event_logger.record(
                event_category="auth",
                event_type="auth_unauthorized",
                severity="WARNING",
                request_id=_request_id(request),
                message=f"Unauthorized API request on {_route_template(request)}.",
                details={"route": _route_template(request), "http_status": 401},
                emit_to_stdout=True,
            )
        except Exception:
            pass
        return JSONResponse(status_code=401, content={"detail": safe_detail})

    @app.exception_handler(LoadShedError)
    async def load_shed_handler(request: Request, exc: LoadShedError):
        record_load_shed(exc.reason)
        req_id = _request_id(request)
        try:
            _container(request).event_logger.record(
                event_category="api",
                event_type="traffic_load_shed",
                severity="WARNING",
                request_id=req_id,
                message=f"Traffic control shed request on {_route_template(request)} ({exc.reason}).",
                details={
                    "route": _route_template(request),
                    "reason": exc.reason,
                    "http_status": 503,
                },
            )
        except Exception:
            pass
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": str(exc.retry_after_seconds)},
            content={"detail": str(exc)},
        )

    @app.exception_handler(ConversationAccessError)
    async def conversation_access_error_handler(request: Request, exc: ConversationAccessError):
        safe_detail = scrub_text(str(exc))
        try:
            _container(request).event_logger.record(
                event_category="auth",
                event_type="auth_forbidden",
                severity="WARNING",
                request_id=_request_id(request),
                message=f"Forbidden cross-user conversation access attempt on {_route_template(request)}.",
                details={
                    "route": _route_template(request),
                    "http_status": 403,
                    "reason": "cross_user_conversation_denied",
                },
                emit_to_stdout=True,
            )
        except Exception:
            pass
        return JSONResponse(status_code=403, content={"detail": safe_detail})

    def _is_database_exception(exc: Exception) -> bool:
        if isinstance(exc, sqlite3.Error):
            return True
        mod = type(exc).__module__ or ""
        return mod.startswith("psycopg")

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception):
        err_name = type(exc).__name__
        route_tpl = _route_template(request)
        req_id = _request_id(request)
        if _is_database_exception(exc):
            logger.error(
                "Database operation failed (%s)",
                err_name,
                extra={"request_id": req_id, "event": "database_error", "error_type": err_name},
            )
            try:
                _container(request).event_logger.record(
                    event_category="api",
                    event_type="api_database_error",
                    severity="ERROR",
                    request_id=req_id,
                    message=f"Database error ({err_name}) on {route_tpl}.",
                    details={"route": route_tpl, "http_status": 503, "error_type": err_name},
                )
            except Exception:
                pass
            return JSONResponse(
                status_code=503,
                content={
                    "detail": (
                        "The database service is temporarily unavailable. "
                        "Please try again shortly."
                    )
                },
            )
        logger.error(
            "Unhandled API exception (%s)",
            err_name,
            extra={"request_id": req_id, "event": "unhandled_api_error", "error_type": err_name},
        )
        try:
            _container(request).event_logger.record(
                event_category="api",
                event_type="api_unhandled_error",
                severity="ERROR",
                request_id=req_id,
                message=f"Unhandled API error ({err_name}) on {route_tpl}.",
                details={"route": route_tpl, "http_status": 500, "error_type": err_name},
            )
        except Exception:
            pass
        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    "An internal error occurred while processing your request. "
                    "Please check server logs for details."
                )
            },
        )

    # ------------------------------------------------------------------
    # Local-development authentication endpoints (NOT production auth)
    # ------------------------------------------------------------------
    @app.get("/api/v1/auth/dev-accounts", tags=["auth"])
    async def list_local_dev_accounts(request: Request) -> dict:
        """Return non-sensitive local-dev account metadata (APP_ENV=local only; never passwords)."""
        c = _container(request)
        if not c.auth_service.is_local_dev_env:
            raise HTTPException(
                status_code=404,
                detail="Local-development test accounts are disabled outside APP_ENV=local.",
            )
        return {
            "app_env": c.settings.app_env,
            "local_dev_only": True,
            "accounts": c.auth_service.list_dev_accounts(),
        }

    @app.post("/api/v1/auth/login", response_model=LoginResponse, tags=["auth"])
    async def login(payload: LoginRequest, request: Request) -> LoginResponse:
        c = _container(request)
        token, sess = await asyncio.to_thread(
            c.auth_service.login, payload.username, payload.password
        )
        return LoginResponse(
            session_token=token,
            user=AuthUserResponse(
                username=sess.username,
                display_name=sess.display_name,
                tenant_id=sess.tenant_id,
                role=sess.role,
                expires_at=sess.expires_at,
            ),
        )

    @app.get("/api/v1/auth/me", response_model=AuthUserResponse, tags=["auth"])
    async def auth_me(request: Request) -> AuthUserResponse:
        c = _container(request)
        sess = c.auth_service.verify_session(_extract_session_token(request))
        return AuthUserResponse(
            username=sess.username,
            display_name=sess.display_name,
            tenant_id=sess.tenant_id,
            role=sess.role,
            expires_at=sess.expires_at,
        )

    @app.post("/api/v1/auth/logout", tags=["auth"])
    async def logout(request: Request) -> dict:
        c = _container(request)
        revoked = c.auth_service.logout(_extract_session_token(request))
        return {"logged_out": True, "session_revoked": revoked}

    # ------------------------------------------------------------------
    # System health
    # ------------------------------------------------------------------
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
            "local_auth": ComponentHealth(
                status="ok",
                backend="jwt_hs256",
                details=(
                    f"JWT ({c.settings.jwt_algorithm}, exp={c.settings.jwt_expire_minutes}m) "
                    "with PBKDF2 passwords & DB revocation"
                    if c.settings.local_auth_required
                    else "Optional JWT authentication"
                ),
            ),
            "langsmith": ComponentHealth(
                status="ok" if c.langsmith_enabled else "disabled",
                backend="langsmith",
                details="Enabled" if c.langsmith_enabled else "Disabled (optional)",
            ),
            "metrics": ComponentHealth(
                status=(
                    "disabled"
                    if not c.settings.metrics_enabled
                    else ("ok" if c.metrics_pusher.health_summary()[0] else "degraded")
                ),
                backend="prometheus",
                details=c.metrics_pusher.health_summary()[1],
            ),
            "event_logger": ComponentHealth(
                status=(
                    "disabled"
                    if not c.settings.db_event_logging_enabled
                    else ("ok" if c.event_logger.health_summary()[0] else "degraded")
                ),
                backend=c.db.backend,
                details=c.event_logger.health_summary()[1],
            ),
            "checkpointer": ComponentHealth(
                status=(
                    "disabled"
                    if not c.settings.durable_checkpoints_enabled
                    else ("ok" if c.checkpointer.health_check()[0] else "degraded")
                ),
                backend=c.checkpointer.backend_name,
                details=c.checkpointer.health_check()[1],
            ),
            "traffic_control": ComponentHealth(
                status="ok" if c.traffic_controller.enabled else "disabled",
                backend=(
                    "local+pg_advisory"
                    if c.traffic_controller.distributed_enabled
                    else "local_semaphore"
                ),
                details=(
                    f"max_concurrent={c.traffic_controller.max_concurrent}, "
                    f"max_queue={c.traffic_controller.max_queue_size}, "
                    f"in_flight={c.traffic_controller.snapshot().in_flight}, "
                    f"shed={c.traffic_controller.snapshot().shed_total}"
                ),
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

    @app.get("/metrics", tags=["system"], include_in_schema=False)
    async def protected_prometheus_metrics(request: Request) -> Response:
        """Protected Prometheus metrics endpoint (NEVER exposed unauthenticated).

        Accepts either:
        1. `METRICS_BEARER_TOKEN` (via `Authorization: Bearer <token>` or HTTP Basic Auth password), OR
        2. A verified JWT belonging to an `admin` user.
        """
        c = _container(request)
        if not c.settings.metrics_enabled:
            raise HTTPException(status_code=404, detail="Metrics endpoint is disabled.")

        expected_scrape = (c.settings.metrics_bearer_token or "").strip()
        scrape_configured = bool(
            expected_scrape
            and not expected_scrape.lower().startswith(("your_", "change_me", "placeholder"))
        )
        auth_hdr = (request.headers.get("Authorization") or "").strip()

        authorized_by_scrape_token = False
        if scrape_configured and auth_hdr:
            if auth_hdr.lower().startswith("bearer "):
                candidate = auth_hdr[7:].strip()
                if hmac.compare_digest(candidate, expected_scrape):
                    authorized_by_scrape_token = True
            elif auth_hdr.lower().startswith("basic "):
                try:
                    decoded = base64.b64decode(auth_hdr[6:].strip()).decode("utf-8")
                    _, _, basic_pw = decoded.partition(":")
                    if hmac.compare_digest(basic_pw, expected_scrape):
                        authorized_by_scrape_token = True
                except Exception:
                    authorized_by_scrape_token = False

        if not authorized_by_scrape_token:
            _require_admin_session(request)

        body_bytes, content_type = render_prometheus_text()
        return Response(content=body_bytes, media_type=content_type)

    # ------------------------------------------------------------------
    # Chat endpoints (authoritatively bound to verified session identity)
    # ------------------------------------------------------------------
    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        c = _container(request)
        t_id, u_id = _require_verified_session(request, payload.tenant_id, payload.user_id)
        bound_payload = payload.model_copy(update={"tenant_id": t_id, "user_id": u_id})
        async with c.traffic_controller.admit("/api/v1/chat"):
            resp = await asyncio.to_thread(c.orchestrator.run, bound_payload)
        c.metrics_pusher.nudge()
        return resp

    @app.post("/api/v1/chat/stream", tags=["chat"])
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        c = _container(request)
        t_id, u_id = _require_verified_session(request, payload.tenant_id, payload.user_id)
        if payload.conversation_id:
            conv_id = validate_identifier(payload.conversation_id, "conversation_id")
            c.conversation_repo.verify_conversation_access(t_id, u_id, conv_id)
        bound_payload = payload.model_copy(update={"tenant_id": t_id, "user_id": u_id})

        async def event_generator() -> AsyncIterator[str]:
            async with c.traffic_controller.admit("/api/v1/chat/stream"):
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

                def _producer() -> None:
                    try:
                        for event_name, data in c.orchestrator.run_stream(bound_payload):
                            loop.call_soon_threadsafe(queue.put_nowait, (event_name, data))
                    except ValueError as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", {"detail": str(exc)}))
                    except ConversationAccessError as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", {"detail": str(exc)}))
                    except Exception as exc:
                        is_db_err = _is_database_exception(exc)
                        msg = (
                            "The database service is temporarily unavailable. Please try again shortly."
                            if is_db_err
                            else "Unable to complete request safely. Check server logs for details."
                        )
                        err_name = type(exc).__name__
                        logger.error(
                            "Streaming chat failed (%s)",
                            err_name,
                            extra={"event": "stream_error", "error_type": err_name},
                        )
                        c.event_logger.record(
                            event_category="api",
                            event_type="api_database_error" if is_db_err else "api_unhandled_error",
                            severity="ERROR",
                            request_id=_request_id(request),
                            tenant_id=t_id,
                            user_id=u_id,
                            message=f"Streaming chat error ({err_name}) on /api/v1/chat/stream.",
                            details={
                                "route": "/api/v1/chat/stream",
                                "http_status": 503 if is_db_err else 500,
                                "error_type": err_name,
                            },
                        )
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            ("error", {"detail": msg}),
                        )
                    finally:
                        c.metrics_pusher.nudge()
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                producer_task = asyncio.create_task(asyncio.to_thread(_producer))
                try:
                    while True:
                        try:
                            item = await asyncio.wait_for(queue.get(), timeout=15.0)
                        except asyncio.TimeoutError:
                            # Periodic SSE comment prevents free-tier reverse proxies (e.g. Render)
                            # from closing idle streaming connections during slower model calls.
                            yield ": keep-alive\n\n"
                            continue
                        if item is None:
                            break
                        event_name, data = item
                        yield _sse_event(event_name, data)
                finally:
                    await producer_task

        # Admit check upfront before returning 200 StreamingResponse if queue is already saturated
        snap = c.traffic_controller.snapshot()
        if (
            c.traffic_controller.enabled
            and snap.in_flight >= snap.max_concurrent
            and snap.waiting >= snap.max_queue_size
        ):
            raise LoadShedError(
                reason="queue_full",
                message="RouteWise AI is currently at capacity. Please retry your request in a few seconds.",
                retry_after_seconds=2,
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # Asynchronous Clarification Endpoints (Pause/Resume without holding semaphore)
    # ------------------------------------------------------------------
    @app.get(
        "/api/v1/chat/clarifications/{clarification_id}",
        response_model=ClarificationPrompt,
        tags=["chat"],
    )
    async def get_clarification(clarification_id: str, request: Request) -> ClarificationPrompt:
        """Fetch a pending clarification prompt (strictly owner-scoped; 403 on cross-user)."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)
        c_id = validate_identifier(clarification_id, "clarification_id")
        try:
            stored = await asyncio.to_thread(c.clarification_repo.get, c_id, t_id, u_id)
        except ClarificationAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if stored is None:
            raise HTTPException(status_code=404, detail="Clarification not found.")
        return stored.to_prompt()

    @app.post(
        "/api/v1/chat/clarifications/{clarification_id}/resume",
        response_model=ChatResponse,
        tags=["chat"],
    )
    async def resume_clarification(
        clarification_id: str,
        payload: ClarificationResumeRequest,
        request: Request,
    ) -> ChatResponse:
        """Resume a paused clarification workflow (acquires a fresh concurrency slot only during resume)."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)
        c_id = validate_identifier(clarification_id, "clarification_id")
        try:
            async with c.traffic_controller.admit("/api/v1/chat/clarifications/resume"):
                resp = await asyncio.to_thread(
                    c.orchestrator.resume_clarification,
                    clarification_id=c_id,
                    tenant_id=t_id,
                    user_id=u_id,
                    resume_req=payload,
                )
            c.metrics_pusher.nudge()
            return resp
        except LoadShedError as exc:
            record_load_shed(exc.reason)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ClarificationAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Clarification not found.") from exc
        except ClarificationStateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post(
        "/api/v1/chat/clarifications/{clarification_id}/resume/stream",
        tags=["chat"],
    )
    async def resume_clarification_stream(
        clarification_id: str,
        payload: ClarificationResumeRequest,
        request: Request,
    ) -> StreamingResponse:
        """Resume a paused clarification workflow with genuine SSE token streaming."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)
        c_id = validate_identifier(clarification_id, "clarification_id")

        try:
            stored = await asyncio.to_thread(c.clarification_repo.get, c_id, t_id, u_id)
        except ClarificationAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if stored is None:
            raise HTTPException(status_code=404, detail="Clarification not found.")
        if stored.status != "PENDING":
            raise HTTPException(
                status_code=409,
                detail=f"Clarification '{c_id}' has already been resolved (status={stored.status}).",
            )

        async def resume_event_generator() -> AsyncIterator[str]:
            async with c.traffic_controller.admit("/api/v1/chat/clarifications/resume/stream"):
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

                def _producer() -> None:
                    try:
                        for event_name, data in c.orchestrator.resume_clarification_stream(
                            clarification_id=c_id,
                            tenant_id=t_id,
                            user_id=u_id,
                            resume_req=payload,
                        ):
                            loop.call_soon_threadsafe(queue.put_nowait, (event_name, data))
                    except Exception as exc:
                        err_name = type(exc).__name__
                        logger.error(
                            "Resumed streaming clarification failed (%s)",
                            err_name,
                            extra={"event": "clarification_stream_error", "error_type": err_name},
                        )
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            ("error", {"detail": "Unable to complete resumed request safely."}),
                        )
                    finally:
                        c.metrics_pusher.nudge()
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                producer_task = loop.run_in_executor(None, _producer)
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
            resume_event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # Conversations (strictly bound to verified session user & tenant)
    # ------------------------------------------------------------------
    @app.get("/api/v1/conversations", response_model=list[ConversationListItem], tags=["conversations"])
    async def list_conversations(
        request: Request,
        tenant_id: str | None = Query(default=None),
        user_id: str | None = Query(default=None),
    ) -> list[ConversationListItem]:
        c = _container(request)
        t_id, u_id = _require_verified_session(request, tenant_id, user_id)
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
        tenant_id: str | None = Query(default=None),
        user_id: str | None = Query(default=None),
    ) -> ConversationDetail:
        c = _container(request)
        t_id, u_id = _require_verified_session(request, tenant_id, user_id)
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

    # ------------------------------------------------------------------
    # Shipments & cache invalidation (scoped to verified session tenant)
    # ------------------------------------------------------------------
    @app.get("/api/v1/shipments", tags=["shipments"])
    async def list_shipments(
        request: Request,
        tenant_id: str | None = Query(default=None),
    ) -> dict:
        c = _container(request)
        t_id, _ = _require_verified_session(request, tenant_id, None)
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
        tenant_id: str | None = Query(default=None),
    ) -> ShipmentInvalidateResponse:
        c = _container(request)
        t_id, _ = _require_verified_session(request, tenant_id, None)
        s_id = validate_identifier(shipment_id, "shipment_id")
        removed = c.semantic_cache.invalidate_by_shipment(tenant_id=t_id, shipment_id=s_id)
        return ShipmentInvalidateResponse(
            shipment_id=s_id.upper(),
            tenant_id=t_id,
            invalidated_cache_entries=removed,
            message=(
                f"Invalidated {removed} cached answer(s) referencing {s_id.upper()} "
                f"for tenant '{t_id}'. Direct shipment updates also auto-invalidate via "
                "trg_shipments_invalidate_semantic_cache."
            ),
        )

    @app.post("/api/v1/cache/cleanup", tags=["cache"])
    async def cleanup_expired_semantic_cache(request: Request) -> dict:
        """Reconcile legacy TTLs and delete expired rows strictly from `semantic_cache` (admin/reviewer only)."""
        c = _container(request)
        _require_reviewer_session(request)
        legacy_deleted, legacy_shortened = c.semantic_cache.reconcile_legacy_ttls()
        removed = c.semantic_cache.cleanup_expired()
        return {
            "expired_entries_removed": removed,
            "legacy_entries_deleted": legacy_deleted,
            "legacy_entries_shortened": legacy_shortened,
            "backend": c.semantic_cache.backend_name,
            "ttl_seconds": int(c.semantic_cache.ttl),
        }

    @app.post("/api/v1/compliance/reingest", tags=["cache"])
    async def reingest_compliance_and_invalidate_cache(request: Request) -> dict:
        """Re-index compliance PDFs and invalidate cached answers for modified/added/removed PDFs."""
        from routewise.rag.ingestion import ingest_compliance_documents

        c = _container(request)
        _require_reviewer_session(request)
        summary = await asyncio.to_thread(
            ingest_compliance_documents,
            c.settings.compliance_docs_dir,
            c.embedder,
            c.doc_store,
            c.settings,
            800,
            120,
            c.db,
            c.semantic_cache,
        )
        return {
            "documents_processed": summary.documents_processed,
            "pages_extracted": summary.pages_extracted,
            "chunks_indexed": summary.chunks_indexed,
            "changed_documents": summary.changed_documents,
            "invalidated_cache_entries": summary.invalidated_cache_entries,
        }

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Human-in-the-Loop (HITL) review endpoints
    # ------------------------------------------------------------------
    @app.get("/api/v1/reviews", response_model=list[HitlReviewItem], tags=["hitl"])
    async def list_reviews(
        request: Request,
        tenant_id: str | None = Query(default=None),
    ) -> list[HitlReviewItem]:
        """List pending and decided reviews (restricted to authenticated admins/reviewers)."""
        c = _container(request)
        _require_reviewer_session(request)
        t_filter = validate_identifier(tenant_id, "tenant_id") if tenant_id else None
        return c.hitl_queue.list_reviews(tenant_id=t_filter)

    @app.get("/api/v1/reviews/simulated-emails", tags=["hitl"])
    async def list_simulated_review_emails(
        request: Request,
        tenant_id: str | None = Query(default=None),
    ) -> dict:
        """Return simulated reviewer emails when EMAIL_PROVIDER=simulated (admins/reviewers only)."""
        c = _container(request)
        _require_reviewer_session(request)
        if c.settings.email_provider != "simulated":
            return {"email_provider": c.settings.email_provider, "emails": []}
        all_emails = c.hitl_queue.notifier.list_simulated_emails(limit=25)
        if tenant_id:
            t_filter = validate_identifier(tenant_id, "tenant_id")
            scoped = [e for e in all_emails if e.get("tenant_id") == t_filter]
        else:
            scoped = all_emails
        return {"email_provider": "simulated", "emails": scoped}

    @app.get(
        "/api/v1/reviews/{review_id}/status",
        response_model=HitlReviewStatusPublic,
        tags=["hitl"],
    )
    async def get_review_status(
        review_id: str,
        request: Request,
        tenant_id: str | None = Query(default=None),
    ) -> HitlReviewStatusPublic:
        """Chat-safe review status for the owning user (or an authorized admin/reviewer)."""
        c = _container(request)
        token = _extract_session_token(request)
        sess = c.auth_service.verify_session(token)
        is_reviewer = sess.role in ("admin", "reviewer")
        t_id = (
            validate_identifier(tenant_id, "tenant_id")
            if (is_reviewer and tenant_id)
            else sess.tenant_id
        )
        r_id = validate_identifier(review_id, "review_id")
        pub = c.hitl_queue.get_public_status(
            tenant_id=t_id,
            review_id=r_id,
            requesting_user_id=sess.username,
            allow_any_user=is_reviewer,
        )
        if not pub:
            raise HTTPException(status_code=404, detail="Review item not found for this user.")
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
        """Protected reviewer inspection: requires BOTH admin/reviewer JWT AND one-time token."""
        c = _container(request)
        _require_reviewer_session(request)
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
        """Protected approve/reject endpoint: requires admin/reviewer JWT AND one-time token."""
        c = _container(request)
        sess = _require_reviewer_session(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        r_id = validate_identifier(review_id, "review_id")
        try:
            updated = c.hitl_queue.record_decision(
                tenant_id=t_id,
                review_id=r_id,
                decision=body.decision,
                approval_token=body.approval_token,
                reviewer_note=body.reviewer_note,
                decided_by=sess.username,
            )
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ReviewAlreadyDecidedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="Review item not found for this organization.")
        return updated

    @app.post(
        "/api/v1/reviews/{review_id}/admin-decision",
        response_model=HitlReviewItem,
        tags=["hitl"],
    )
    async def admin_decide_review(
        review_id: str,
        body: HitlAdminDecisionRequest,
        request: Request,
        tenant_id: str = Query(default="tenant-acme"),
    ) -> HitlReviewItem:
        """Approve/reject from the signed-in Admin Review Portal (strictly admin/reviewer JWT)."""
        c = _container(request)
        sess = _require_reviewer_session(request)
        t_id = validate_identifier(tenant_id, "tenant_id")
        r_id = validate_identifier(review_id, "review_id")
        try:
            updated = c.hitl_queue.record_decision(
                tenant_id=t_id,
                review_id=r_id,
                decision=body.decision,
                reviewer_note=body.reviewer_note,
                decided_by=sess.username,
                require_token=False,
            )
        except ReviewAlreadyDecidedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="Review item not found for this organization.")
        return updated

    # ------------------------------------------------------------------
    # Protected Administrator Event Log Endpoints (role == "admin" only)
    # ------------------------------------------------------------------
    @app.get("/api/v1/admin/logs", tags=["admin"])
    async def list_application_event_logs(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        event_category: str | None = Query(default=None),
        event_type: str | None = Query(default=None),
        severity: str | None = Query(default=None),
    ) -> dict:
        """Query sanitized `application_logs` entries (restricted strictly to `admin` role)."""
        c = _container(request)
        _require_admin_session(request)
        c.event_logger.flush(timeout=0.5)
        items = await asyncio.to_thread(
            c.event_logger.list_events,
            limit=limit,
            event_category=event_category,
            event_type=event_type,
            severity=severity,
        )
        return {
            "count": len(items),
            "retention_days": c.event_logger.retention_days,
            "logs": items,
        }

    @app.post("/api/v1/admin/logs/cleanup", tags=["admin"])
    async def cleanup_expired_application_logs(request: Request) -> dict:
        """Delete expired rows strictly from `application_logs` (`admin` role only)."""
        c = _container(request)
        _require_admin_session(request)
        removed = await asyncio.to_thread(c.event_logger.cleanup_expired)
        return {
            "expired_logs_removed": removed,
            "retention_days": c.event_logger.retention_days,
        }

    # ------------------------------------------------------------------
    # PDF-Based Question Answering & Downloadable PDF Report Endpoints
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/pdf-qa/upload",
        response_model=PdfQaRunResponse,
        tags=["pdf-qa"],
    )
    async def upload_questions_pdf(
        request: Request,
        file: UploadFile = File(...),
        bypass_cache: bool = Form(default=False),
    ) -> PdfQaRunResponse:
        """Upload a PDF containing questions, deduplicate by SHA-256 per user, and answer via LangGraph."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)

        # Read up to max_mb + 1 byte to reject oversized uploads cleanly before buffering huge payloads
        max_bytes = max(1, int(c.settings.pdf_upload_max_mb)) * 1024 * 1024
        file_bytes = await file.read(max_bytes + 1)
        if len(file_bytes) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the maximum allowed size of {c.settings.pdf_upload_max_mb} MB.",
            )

        try:
            async with c.traffic_controller.admit("/api/v1/pdf-qa/upload"):
                return await c.pdf_qa_processor.process_pdf(
                    filename=file.filename,
                    content_type=file.content_type,
                    file_bytes=file_bytes,
                    tenant_id=t_id,
                    user_id=u_id,
                    bypass_cache=bypass_cache,
                )
        except LoadShedError as exc:
            record_load_shed(exc.reason)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PdfValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PdfExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post(
        "/api/v1/pdf-qa/upload-batch",
        response_model=PdfQaBatchResponse,
        tags=["pdf-qa"],
    )
    async def upload_questions_pdf_batch(
        request: Request,
        files: list[UploadFile] = File(...),
        bypass_cache: bool = Form(default=False),
    ) -> PdfQaBatchResponse:
        """Upload up to `pdf_upload_max_files` PDFs, enforcing per-file, total-size, and page limits."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)

        if not files:
            raise HTTPException(status_code=400, detail="Please upload at least one PDF file.")

        max_files = int(c.settings.pdf_upload_max_files)
        if len(files) > max_files:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Too many files uploaded ({len(files)}). "
                    f"Maximum allowed is {max_files} PDF files per upload."
                ),
            )

        max_file_bytes = max(1, int(c.settings.pdf_upload_max_mb)) * 1024 * 1024
        max_total_bytes = max(1, int(c.settings.pdf_upload_max_total_mb)) * 1024 * 1024

        buffered: list[tuple[str | None, str | None, bytes]] = []
        total_bytes = 0
        for upload in files:
            data = await upload.read(max_file_bytes + 1)
            if len(data) > max_file_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"File '{upload.filename or 'unknown.pdf'}' exceeds the maximum "
                        f"allowed size of {c.settings.pdf_upload_max_mb} MB per PDF."
                    ),
                )
            total_bytes += len(data)
            if total_bytes > max_total_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Total upload size exceeds the maximum allowed limit of "
                        f"{c.settings.pdf_upload_max_total_mb} MB per upload."
                    ),
                )
            buffered.append((upload.filename, upload.content_type, data))

        runs: list[PdfQaRunResponse] = []
        try:
            async with c.traffic_controller.admit("/api/v1/pdf-qa/upload-batch"):
                for fname, ctype, payload in buffered:
                    run = await c.pdf_qa_processor.process_pdf(
                        filename=fname,
                        content_type=ctype,
                        file_bytes=payload,
                        tenant_id=t_id,
                        user_id=u_id,
                        bypass_cache=bypass_cache,
                    )
                    runs.append(run)
        except LoadShedError as exc:
            record_load_shed(exc.reason)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PdfValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PdfExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return PdfQaBatchResponse(
            total_files=len(runs),
            total_bytes=total_bytes,
            total_questions=sum(r.total_questions for r in runs),
            total_answered=sum(r.answered_count for r in runs),
            generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            runs=runs,
        )

    @app.get(
        "/api/v1/pdf-qa/runs",
        response_model=list[PdfQaRunSummary],
        tags=["pdf-qa"],
    )
    async def list_pdf_qa_runs(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> list[PdfQaRunSummary]:
        """List recent PDF Q&A runs owned strictly by the authenticated user."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)
        return await asyncio.to_thread(c.pdf_qa_repo.list_runs, t_id, u_id, limit)

    @app.get(
        "/api/v1/pdf-qa/runs/{run_id}",
        response_model=PdfQaRunResponse,
        tags=["pdf-qa"],
    )
    async def get_pdf_qa_run(run_id: str, request: Request) -> PdfQaRunResponse:
        """Retrieve a specific PDF Q&A run (strictly owner-scoped; 403 on cross-user access)."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)
        r_id = validate_identifier(run_id, "run_id")
        try:
            run = await asyncio.to_thread(c.pdf_qa_repo.get_run, r_id, t_id, u_id)
        except PdfQaAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if run is None:
            raise HTTPException(status_code=404, detail="PDF Q&A run not found.")
        return await asyncio.to_thread(hydrate_hitl_statuses, run, t_id, u_id, c.hitl_queue)

    @app.get(
        "/api/v1/pdf-qa/runs/{run_id}/report",
        tags=["pdf-qa"],
    )
    async def download_pdf_qa_report(run_id: str, request: Request) -> Response:
        """Generate and return a downloadable ReportLab PDF report for an authorized Q&A run."""
        c = _container(request)
        t_id, u_id = _require_verified_session(request)
        r_id = validate_identifier(run_id, "run_id")
        try:
            run = await asyncio.to_thread(c.pdf_qa_repo.get_run, r_id, t_id, u_id)
        except PdfQaAccessError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if run is None:
            raise HTTPException(status_code=404, detail="PDF Q&A run not found.")

        hydrated_run = await asyncio.to_thread(hydrate_hitl_statuses, run, t_id, u_id, c.hitl_queue)
        pdf_bytes = await asyncio.to_thread(generate_qa_pdf_report, hydrated_run, t_id, u_id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="routewise_qa_report_{r_id}.pdf"'
            },
        )

    return app
