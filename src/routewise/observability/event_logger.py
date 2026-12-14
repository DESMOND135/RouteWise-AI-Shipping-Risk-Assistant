"""Non-blocking, secret-scrubbed application event logger backed by PostgreSQL/SQLite.

Design principles:
1. Selected high-signal events only: authentication successes/failures/revocations,
   unauthorized access attempts, API errors, tool timeouts/failures, guardrail blocks,
   and Human-in-the-Loop review lifecycle events.
2. Strict privacy & secret exclusion: forbidden keys (passwords, tokens, API keys,
   connection strings, raw questions, draft/final answers, message content) are stripped
   before queuing, and all remaining text fields pass through `scrub_text()`.
3. Non-blocking resilience: `record()` enqueues onto an in-memory bounded `queue.Queue`
   via `put_nowait()` (<0.1 ms) and returns immediately. A background daemon worker
   persists rows to `application_logs` using a short DB connection timeout (`2s`).
   If Neon/PostgreSQL is unreachable or slow, user requests are neither crashed nor
   delayed, while standard output (`stdout` / Render Logs) continues receiving every log.
4. Configurable retention: every row carries `expires_at` (`DB_EVENT_LOG_RETENTION_DAYS`,
   default 30 days), and `cleanup_expired()` deletes expired rows strictly from
   `application_logs` without touching shipments, conversations, or semantic cache.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from routewise.config import Settings
from routewise.observability.logging_config import get_logger, scrub_text

if TYPE_CHECKING:
    from routewise.storage.database import DatabaseManager

logger = get_logger("routewise.observability.event_logger")

VALID_SEVERITIES = {"INFO", "WARNING", "ERROR", "CRITICAL"}

_FORBIDDEN_DETAIL_KEY_SUBSTRINGS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "database_url",
    "redis_url",
    "dsn",
    "question",
    "raw_question",
    "sanitized_question",
    "answer",
    "draft_answer",
    "final_answer",
    "content",
    "message_body",
    "prompt",
)


def _is_forbidden_detail_key(key: str) -> bool:
    lowered = key.strip().lower()
    return any(sub in lowered for sub in _FORBIDDEN_DETAIL_KEY_SUBSTRINGS)


def sanitize_event_details(raw: dict[str, Any] | None, depth: int = 0) -> dict[str, Any]:
    """Strip sensitive/content keys and scrub all remaining string values."""
    if not raw or not isinstance(raw, dict) or depth > 2:
        return {}
    clean: dict[str, Any] = {}
    for k, val in raw.items():
        key_str = str(k).strip()
        if not key_str or _is_forbidden_detail_key(key_str):
            continue
        safe_key = key_str[:48]
        if val is None or isinstance(val, (bool, int, float)):
            clean[safe_key] = val
        elif isinstance(val, str):
            clean[safe_key] = scrub_text(val)[:240]
        elif isinstance(val, (list, tuple)):
            items: list[Any] = []
            for elem in list(val)[:12]:
                if elem is None or isinstance(elem, (bool, int, float)):
                    items.append(elem)
                else:
                    items.append(scrub_text(str(elem))[:160])
            clean[safe_key] = items
        elif isinstance(val, dict):
            clean[safe_key] = sanitize_event_details(val, depth=depth + 1)
        else:
            clean[safe_key] = scrub_text(str(val))[:160]
    return clean


def _clean_optional_id(val: str | None, max_len: int = 64) -> str | None:
    if val is None:
        return None
    stripped = scrub_text(str(val).strip())
    if not stripped:
        return None
    return stripped[:max_len]


@dataclass(frozen=True)
class QueuedAppEvent:
    event_epoch: float
    expires_epoch: float
    severity: str
    event_category: str
    event_type: str
    request_id: str | None
    tenant_id: str | None
    user_id: str | None
    message: str
    details: dict[str, Any]


class ApplicationEventLogger:
    """Asynchronous, non-blocking writer for the `application_logs` database table."""

    CLEANUP_INTERVAL_SECONDS = 600.0
    ERROR_LOG_COOLDOWN_SECONDS = 30.0

    def __init__(
        self,
        db: DatabaseManager,
        settings: Settings,
        *,
        retention_seconds_override: float | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.enabled: bool = bool(settings.db_event_logging_enabled)
        self.retention_days: int = int(settings.db_event_log_retention_days)
        self.retention_seconds: float = (
            float(retention_seconds_override)
            if retention_seconds_override is not None
            else float(self.retention_days * 86400)
        )
        self.connect_timeout_seconds: int = int(settings.db_event_log_connect_timeout_seconds)
        self._queue: queue.Queue[QueuedAppEvent | None] = queue.Queue(
            maxsize=int(settings.db_event_log_queue_maxsize)
        )
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._last_cleanup_monotonic: float = 0.0
        self._last_error_log_monotonic: float = 0.0

        self.enqueued_count: int = 0
        self.persisted_count: int = 0
        self.write_failure_count: int = 0
        self.dropped_count: int = 0

        if self.enabled:
            self._start_worker()

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._run_worker,
            name="rw-app-event-logger",
            daemon=True,
        )
        self._worker.start()

    def _log_rate_limited_warning(self, msg: str, error_type: str) -> None:
        now_m = time.monotonic()
        if (now_m - self._last_error_log_monotonic) >= self.ERROR_LOG_COOLDOWN_SECONDS:
            self._last_error_log_monotonic = now_m
            logger.warning(
                msg,
                error_type,
                extra={"event": "db_event_log_write_failed", "error_type": error_type},
            )

    def _run_worker(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.4)
            except queue.Empty:
                continue

            try:
                if item is None:
                    return
                self._persist_item(item)
                now_m = time.monotonic()
                if (now_m - self._last_cleanup_monotonic) >= self.CLEANUP_INTERVAL_SECONDS:
                    self._last_cleanup_monotonic = now_m
                    self.cleanup_expired()
            finally:
                self._queue.task_done()

    def _persist_item(self, item: QueuedAppEvent) -> bool:
        try:
            ev_dt = datetime.fromtimestamp(item.event_epoch, tz=timezone.utc)
            exp_dt = datetime.fromtimestamp(item.expires_epoch, tz=timezone.utc)
            details_str = json.dumps(item.details, default=str)

            with self.db.write_connection(connect_timeout=self.connect_timeout_seconds) as conn:
                if self.db.backend == "postgresql":
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO application_logs (
                            event_time, severity, event_category, event_type,
                            request_id, tenant_id, user_id, message, details_json, expires_at
                        ) VALUES (
                            %s, %s, %s, %s,
                            %s, %s, %s, %s, %s::jsonb, %s
                        )
                        """,
                        (
                            ev_dt,
                            item.severity,
                            item.event_category,
                            item.event_type,
                            item.request_id,
                            item.tenant_id,
                            item.user_id,
                            item.message,
                            details_str,
                            exp_dt,
                        ),
                    )
                else:
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO application_logs (
                            event_time, event_time_epoch, severity, event_category, event_type,
                            request_id, tenant_id, user_id, message, details_json,
                            expires_at, expires_at_epoch
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s,
                            %s, %s
                        )
                        """,
                        (
                            ev_dt.isoformat(),
                            item.event_epoch,
                            item.severity,
                            item.event_category,
                            item.event_type,
                            item.request_id,
                            item.tenant_id,
                            item.user_id,
                            item.message,
                            details_str,
                            exp_dt.isoformat(),
                            item.expires_epoch,
                        ),
                    )
                conn.commit()
            self.persisted_count += 1
            return True
        except Exception as exc:
            self.write_failure_count += 1
            self._log_rate_limited_warning(
                "Database application_logs write failed (%s); stdout operational logs continue.",
                type(exc).__name__,
            )
            return False

    def record(
        self,
        *,
        event_category: str,
        event_type: str,
        message: str,
        severity: str = "INFO",
        request_id: str | None = None,
        tenant_id: str | None = None,
        user_id: str | None = None,
        details: dict[str, Any] | None = None,
        emit_to_stdout: bool = False,
    ) -> bool:
        """Sanitize and enqueue a selected application event without blocking the caller."""
        sev = (severity or "INFO").strip().upper()
        if sev not in VALID_SEVERITIES:
            sev = "INFO"
        safe_category = scrub_text((event_category or "system").strip().lower())[:32] or "system"
        safe_type = scrub_text((event_type or "event").strip().lower())[:64] or "event"
        safe_msg = scrub_text((message or safe_type).strip())[:500]
        safe_req = _clean_optional_id(request_id, max_len=64)
        safe_tenant = _clean_optional_id(tenant_id, max_len=64)
        safe_user = _clean_optional_id(user_id, max_len=64)
        safe_details = sanitize_event_details(details)

        if emit_to_stdout:
            extra_fields: dict[str, Any] = {"event": safe_type}
            if safe_req:
                extra_fields["request_id"] = safe_req
            if safe_tenant:
                extra_fields["tenant_id"] = safe_tenant
            if safe_user:
                extra_fields["user_id"] = safe_user
            log_fn = getattr(logger, sev.lower(), logger.info)
            log_fn("%s", safe_msg, extra=extra_fields)

        if not self.enabled:
            return False

        if self._worker is None or not self._worker.is_alive():
            self._start_worker()

        now_epoch = time.time()
        queued = QueuedAppEvent(
            event_epoch=now_epoch,
            expires_epoch=now_epoch + float(self.retention_seconds),
            severity=sev,
            event_category=safe_category,
            event_type=safe_type,
            request_id=safe_req,
            tenant_id=safe_tenant,
            user_id=safe_user,
            message=safe_msg,
            details=safe_details,
        )
        try:
            self._queue.put_nowait(queued)
            self.enqueued_count += 1
            return True
        except queue.Full:
            self.dropped_count += 1
            self._log_rate_limited_warning(
                "Database application_logs queue full (%s); dropping DB log entry without delaying request.",
                "QueueFull",
            )
            return False

    def flush(self, timeout: float = 3.0) -> bool:
        """Wait up to `timeout` seconds for queued DB log writes to drain."""
        deadline = time.monotonic() + max(0.05, float(timeout))
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self._queue.unfinished_tasks == 0

    def stop(self, timeout: float = 2.0) -> None:
        """Flush pending events and stop the background worker thread gracefully."""
        self.flush(timeout=min(1.0, timeout))
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=max(0.2, float(timeout)))

    def cleanup_expired(self) -> int:
        """Delete expired rows strictly from `application_logs` (never other tables)."""
        now_epoch = time.time()
        now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
        try:
            with self.db.write_connection(connect_timeout=self.connect_timeout_seconds) as conn:
                if self.db.backend == "postgresql":
                    removed = self.db.execute_write(
                        conn,
                        "DELETE FROM application_logs WHERE expires_at <= %s",
                        (now_dt,),
                    )
                else:
                    removed = self.db.execute_write(
                        conn,
                        "DELETE FROM application_logs WHERE expires_at_epoch <= %s",
                        (now_epoch,),
                    )
                conn.commit()
            return removed
        except Exception as exc:
            self._log_rate_limited_warning(
                "Database application_logs retention cleanup failed (%s).",
                type(exc).__name__,
            )
            return 0

    def list_events(
        self,
        *,
        limit: int = 50,
        event_category: str | None = None,
        event_type: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query non-expired application log rows (restricted to admin API callers)."""
        safe_limit = max(1, min(int(limit), 200))
        now_epoch = time.time()
        now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)

        clauses: list[str] = []
        params: list[Any] = []
        if self.db.backend == "postgresql":
            clauses.append("expires_at > %s")
            params.append(now_dt)
        else:
            clauses.append("expires_at_epoch > %s")
            params.append(now_epoch)

        if event_category:
            clauses.append("LOWER(event_category) = LOWER(%s)")
            params.append(event_category.strip())
        if event_type:
            clauses.append("LOWER(event_type) = LOWER(%s)")
            params.append(event_type.strip())
        if severity:
            clauses.append("UPPER(severity) = UPPER(%s)")
            params.append(severity.strip())

        order_col = "event_time" if self.db.backend == "postgresql" else "event_time_epoch"
        sql = f"""
        SELECT log_id, event_time, severity, event_category, event_type,
               request_id, tenant_id, user_id, message, details_json, expires_at
        FROM application_logs
        WHERE {' AND '.join(clauses)}
        ORDER BY {order_col} DESC, log_id DESC
        LIMIT %s
        """
        params.append(safe_limit)

        with self.db.write_connection(connect_timeout=self.connect_timeout_seconds) as conn:
            rows = self.db.execute_fetchall(conn, sql, tuple(params))

        results: list[dict[str, Any]] = []
        for r in rows:
            raw_det = r.get("details_json")
            if isinstance(raw_det, dict):
                det = raw_det
            elif isinstance(raw_det, str) and raw_det.strip():
                try:
                    det = json.loads(raw_det)
                except Exception:
                    det = {}
            else:
                det = {}
            results.append(
                {
                    "log_id": int(r["log_id"]),
                    "event_time": str(r["event_time"]),
                    "severity": str(r["severity"]),
                    "event_category": str(r["event_category"]),
                    "event_type": str(r["event_type"]),
                    "request_id": r.get("request_id"),
                    "tenant_id": r.get("tenant_id"),
                    "user_id": r.get("user_id"),
                    "message": str(r["message"]),
                    "details": det,
                    "expires_at": str(r["expires_at"]),
                }
            )
        return results

    def health_summary(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, "Disabled via DB_EVENT_LOGGING_ENABLED=false"
        worker_ok = bool(self._worker and self._worker.is_alive())
        return (
            worker_ok,
            f"Async queue active ({self.db.backend}, retention={self.retention_days}d, "
            f"persisted={self.persisted_count}, failures={self.write_failure_count}, "
            f"dropped={self.dropped_count})",
        )
