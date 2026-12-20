"""Async traffic management: concurrency control, bounded queue, backpressure, and load shedding.

Architecture:
- Local single-instance protection (always active when enabled):
  * `max_concurrent_requests`: active in-flight limit enforced via an `asyncio.Semaphore`.
  * `max_queue_size`: bounded waiting room; when `waiting >= max_queue_size`, new requests
    are shed immediately (`LoadShedError` -> `HTTP 503` with `Retry-After`) instead of
    consuming unbounded RAM.
  * `max_wait_seconds`: admission timeout; if a queued request waits longer than this
    threshold for an execution slot, it is shed with `HTTP 503` backpressure.
- Optional multi-instance coordination (`distributed_enabled=True` on PostgreSQL):
  * Uses PostgreSQL session-level `pg_try_advisory_lock(lock_key)` across a bounded set
    of slots (`distributed_max_slots`), avoiding the need for Redis or another broker.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator

from routewise.config import Settings
from routewise.observability.logging_config import get_logger

if TYPE_CHECKING:
    from routewise.storage.database import DatabaseManager

logger = get_logger("routewise.api.traffic")

# Distinct namespace key for PostgreSQL advisory locks (avoids colliding with cache single-flight)
_PG_TRAFFIC_LOCK_NAMESPACE = 720_100


class LoadShedError(RuntimeError):
    """Raised when admission control sheds a request due to queue saturation or wait timeout."""

    def __init__(self, reason: str, message: str, retry_after_seconds: int = 2) -> None:
        super().__init__(message)
        self.reason = reason  # queue_full | queue_timeout | distributed_busy
        self.retry_after_seconds = retry_after_seconds


@dataclass
class TrafficSnapshot:
    enabled: bool
    max_concurrent: int
    max_queue_size: int
    max_wait_seconds: float
    in_flight: int
    waiting: int
    admitted_total: int
    shed_total: int
    distributed_enabled: bool


class TrafficController:
    """Bounded-queue async admission controller with optional PostgreSQL advisory-lock slots."""

    def __init__(self, settings: Settings, db: DatabaseManager | None = None) -> None:
        self.enabled: bool = bool(settings.traffic_control_enabled)
        self.max_concurrent: int = int(settings.traffic_max_concurrent_requests)
        self.max_queue_size: int = int(settings.traffic_max_queue_size)
        self.max_wait_seconds: float = float(settings.traffic_max_queue_wait_seconds)
        self.distributed_enabled: bool = bool(
            settings.traffic_distributed_pg_locks_enabled
            and db is not None
            and db.backend == "postgresql"
        )
        self.distributed_max_slots: int = int(settings.traffic_distributed_max_slots)
        self._db = db

        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._in_flight: int = 0
        self._waiting: int = 0
        self._admitted_total: int = 0
        self._shed_total: int = 0

    def snapshot(self) -> TrafficSnapshot:
        return TrafficSnapshot(
            enabled=self.enabled,
            max_concurrent=self.max_concurrent,
            max_queue_size=self.max_queue_size,
            max_wait_seconds=self.max_wait_seconds,
            in_flight=self._in_flight,
            waiting=self._waiting,
            admitted_total=self._admitted_total,
            shed_total=self._shed_total,
            distributed_enabled=self.distributed_enabled,
        )

    def _acquire_pg_slot(self) -> tuple[Any, int] | None:
        """Try to acquire one PostgreSQL advisory lock slot across `1..distributed_max_slots`."""
        if not self.distributed_enabled or self._db is None:
            return None
        try:
            ctx = self._db.write_connection(connect_timeout=2)
            conn = ctx.__enter__()
            for slot in range(self.distributed_max_slots):
                row = self._db.execute_fetchone(
                    conn,
                    "SELECT pg_try_advisory_lock(%s, %s) AS locked",
                    (_PG_TRAFFIC_LOCK_NAMESPACE, slot),
                )
                if row and row.get("locked"):
                    return (ctx, conn), slot
            ctx.__exit__(None, None, None)
            return None
        except Exception as exc:
            logger.warning(
                "PostgreSQL distributed admission check failed (%s); falling back to local control.",
                type(exc).__name__,
            )
            return None

    def _release_pg_slot(self, handle: tuple[Any, int] | None) -> None:
        if handle is None or self._db is None:
            return
        (ctx, conn), slot = handle
        try:
            self._db.execute_fetchone(
                conn,
                "SELECT pg_advisory_unlock(%s, %s)",
                (_PG_TRAFFIC_LOCK_NAMESPACE, slot),
            )
        except Exception:
            pass
        finally:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass

    @asynccontextmanager
    async def admit(self, route: str = "/api/v1/chat") -> AsyncIterator[None]:
        """Acquire a concurrency slot or shed load cleanly with `LoadShedError`."""
        if not self.enabled:
            yield
            return

        # Fast-path queue bound check before awaiting semaphore
        if self._in_flight >= self.max_concurrent and self._waiting >= self.max_queue_size:
            self._shed_total += 1
            logger.warning(
                "Load shedding request on %s: queue full (in_flight=%d, waiting=%d)",
                route,
                self._in_flight,
                self._waiting,
                extra={"event": "traffic_load_shed", "status": "queue_full"},
            )
            raise LoadShedError(
                reason="queue_full",
                message=(
                    "RouteWise AI is currently at capacity. Please retry your request in a few seconds."
                ),
                retry_after_seconds=2,
            )

        self._waiting += 1
        acquired_local = False
        pg_handle: tuple[Any, int] | None = None
        try:
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self.max_wait_seconds)
                acquired_local = True
            except asyncio.TimeoutError as exc:
                self._shed_total += 1
                logger.warning(
                    "Backpressure timeout on %s after %.2fs (in_flight=%d, waiting=%d)",
                    route,
                    self.max_wait_seconds,
                    self._in_flight,
                    self._waiting,
                    extra={"event": "traffic_load_shed", "status": "queue_timeout"},
                )
                raise LoadShedError(
                    reason="queue_timeout",
                    message=(
                        "Request waited too long in the server queue due to high traffic. "
                        "Please try again shortly."
                    ),
                    retry_after_seconds=3,
                ) from exc
        finally:
            self._waiting = max(0, self._waiting - 1)

        if self.distributed_enabled:
            pg_handle = await asyncio.to_thread(self._acquire_pg_slot)
            if pg_handle is None:
                self._semaphore.release()
                self._shed_total += 1
                raise LoadShedError(
                    reason="distributed_busy",
                    message=(
                        "All shared PostgreSQL worker slots are currently busy. "
                        "Please retry shortly."
                    ),
                    retry_after_seconds=2,
                )

        self._in_flight += 1
        self._admitted_total += 1
        try:
            yield
        finally:
            self._in_flight = max(0, self._in_flight - 1)
            if pg_handle is not None:
                await asyncio.to_thread(self._release_pg_slot, pg_handle)
            if acquired_local:
                self._semaphore.release()
