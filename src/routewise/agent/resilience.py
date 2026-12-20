"""Circuit breakers and bounded exponential backoff with full jitter for tools and LLM calls."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from routewise.agent.budget import ExecutionBudget
from routewise.observability.logging_config import get_logger

logger = get_logger("routewise.agent.resilience")

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised when a service circuit breaker is OPEN and short-circuits a call."""

    def __init__(self, service_name: str, retry_after_seconds: float) -> None:
        self.service_name = service_name
        self.retry_after_seconds = max(0.0, float(retry_after_seconds))
        super().__init__(
            f"Service '{service_name}' is temporarily paused by circuit breaker "
            f"(retry in ~{self.retry_after_seconds:.0f}s)."
        )


def compute_backoff_delay(
    attempt: int,
    base_delay_seconds: float = 0.2,
    max_delay_seconds: float = 2.0,
) -> float:
    """Full-jitter exponential backoff: `uniform(0, min(max_delay, base * 2^attempt))`."""
    cap = min(float(max_delay_seconds), float(base_delay_seconds) * (2 ** max(0, int(attempt))))
    return random.uniform(0.0, max(0.0, cap))


@dataclass
class CircuitBreakerState:
    service_name: str
    state: str  # CLOSED | OPEN | HALF_OPEN
    consecutive_failures: int
    failure_threshold: int
    cooldown_seconds: float
    retry_after_seconds: float


class CircuitBreaker:
    """Thread-safe three-state circuit breaker (`CLOSED` -> `OPEN` -> `HALF_OPEN`)."""

    def __init__(
        self,
        service_name: str,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.service_name = service_name
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.1, float(cooldown_seconds))
        self._clock = clock
        self._lock = threading.Lock()

        self._state: str = "CLOSED"
        self._consecutive_failures: int = 0
        self._opened_at: float = 0.0
        self._half_open_in_flight: bool = False

    def allow_request(self) -> tuple[bool, float]:
        """Return `(allowed, retry_after_seconds)`."""
        with self._lock:
            if self._state == "CLOSED":
                return True, 0.0
            if self._state == "OPEN":
                elapsed = self._clock() - self._opened_at
                if elapsed >= self.cooldown_seconds:
                    self._state = "HALF_OPEN"
                    self._half_open_in_flight = True
                    logger.info(
                        "Circuit breaker HALF_OPEN for %s: allowing single recovery probe.",
                        self.service_name,
                        extra={"event": "circuit_breaker_half_open", "tool_name": self.service_name},
                    )
                    return True, 0.0
                return False, max(0.0, self.cooldown_seconds - elapsed)
            # HALF_OPEN: allow only one probe at a time
            if not self._half_open_in_flight:
                self._half_open_in_flight = True
                return True, 0.0
            return False, 1.0

    def record_success(self) -> None:
        with self._lock:
            prev = self._state
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._opened_at = 0.0
            self._half_open_in_flight = False
            if prev != "CLOSED":
                logger.info(
                    "Circuit breaker CLOSED for %s after successful recovery probe.",
                    self.service_name,
                    extra={"event": "circuit_breaker_closed", "tool_name": self.service_name},
                )

    def record_failure(self) -> bool:
        """Record a failed attempt; returns True if the circuit transitioned into OPEN."""
        with self._lock:
            self._consecutive_failures += 1
            self._half_open_in_flight = False
            if self._state == "HALF_OPEN" or self._consecutive_failures >= self.failure_threshold:
                was_open = self._state == "OPEN"
                self._state = "OPEN"
                self._opened_at = self._clock()
                if not was_open:
                    logger.warning(
                        "Circuit breaker OPENED for %s after %d consecutive failure(s) (cooldown=%.1fs).",
                        self.service_name,
                        self._consecutive_failures,
                        self.cooldown_seconds,
                        extra={"event": "circuit_breaker_opened", "tool_name": self.service_name},
                    )
                    return True
            return False

    def snapshot(self) -> CircuitBreakerState:
        with self._lock:
            retry_after = 0.0
            if self._state == "OPEN":
                retry_after = max(0.0, self.cooldown_seconds - (self._clock() - self._opened_at))
            return CircuitBreakerState(
                service_name=self.service_name,
                state=self._state,
                consecutive_failures=self._consecutive_failures,
                failure_threshold=self.failure_threshold,
                cooldown_seconds=self.cooldown_seconds,
                retry_after_seconds=round(retry_after, 2),
            )


class CircuitBreakerRegistry:
    """Manages per-tool and per-service circuit breakers."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.1, float(cooldown_seconds))
        self._lock = threading.Lock()
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, service_name: str) -> CircuitBreaker:
        with self._lock:
            if service_name not in self._breakers:
                self._breakers[service_name] = CircuitBreaker(
                    service_name=service_name,
                    failure_threshold=self.failure_threshold,
                    cooldown_seconds=self.cooldown_seconds,
                )
            return self._breakers[service_name]

    def snapshots(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                name: {
                    "state": b.snapshot().state,
                    "consecutive_failures": b.snapshot().consecutive_failures,
                    "retry_after_seconds": b.snapshot().retry_after_seconds,
                }
                for name, b in self._breakers.items()
            }


def execute_with_resilience(
    fn: Callable[[], T],
    *,
    service_name: str,
    breaker: CircuitBreaker | None = None,
    budget: ExecutionBudget | None = None,
    max_retries: int = 2,
    base_delay_seconds: float = 0.2,
    max_delay_seconds: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Run `fn` protected by a circuit breaker, execution budget, and jittered exponential backoff."""
    last_exc: Exception | None = None
    attempts_allowed = max(0, int(max_retries)) + 1

    for attempt in range(attempts_allowed):
        if breaker is not None:
            allowed, retry_after = breaker.allow_request()
            if not allowed:
                raise CircuitOpenError(service_name, retry_after)

        try:
            result = fn()
            if breaker is not None:
                breaker.record_success()
            return result
        except Exception as exc:
            last_exc = exc
            opened = breaker.record_failure() if breaker is not None else False
            if opened:
                # Circuit just opened: stop retrying immediately to avoid hammering failing service
                raise
            is_last_attempt = attempt >= (attempts_allowed - 1)
            if is_last_attempt:
                raise
            if budget is not None and not budget.can_retry(attempt):
                raise
            delay = compute_backoff_delay(
                attempt=attempt,
                base_delay_seconds=base_delay_seconds,
                max_delay_seconds=max_delay_seconds,
            )
            if budget is not None:
                budget.record_retry()
                delay = min(delay, max(0.0, budget.remaining_wall_seconds - 0.1))
            if delay > 0:
                sleep_fn(delay)

    assert last_exc is not None
    raise last_exc
