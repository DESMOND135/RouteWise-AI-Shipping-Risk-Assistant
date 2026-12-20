"""Prometheus metrics & optional Grafana Cloud Free HTTPS push exporter for RouteWise AI.

Privacy & cardinality design:
- Metric labels ONLY use bounded, low-cardinality operational categories (`method`,
  normalized FastAPI `route` template, `status_code`, `tool_name`, `status`, `is_mock`,
  `result`, `stage`, `action`, `provider`, `model`, `token_type`).
- NEVER puts user IDs, conversation IDs, shipment IDs, raw questions, emails, tokens,
  or secrets into metric names or labels.
- `GET /metrics` is NEVER exposed unauthenticated: callers must present either
  `METRICS_BEARER_TOKEN` or a verified `admin` JWT.
- For hosted free-tier deployments (e.g., Render Free -> Grafana Cloud Free Hosted
  Prometheus), `GrafanaCloudMetricsPusher` pushes all registered metrics over outbound
  HTTPS (`POST <GRAFANA_CLOUD_PUSH_URL>` using Influx Line Protocol with field `value`
  so Grafana Cloud Mimir preserves exact Prometheus metric names).
- LLM token counters (`routewise_llm_tokens_total`) are incremented ONLY when the
  provider reliably reports integer token counts (`usage_metadata` / `token_usage`).
  Dollar cost is intentionally NOT estimated because Groq runs on a $0 free tier and
  API responses do not carry authoritative per-token billing rates.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import httpx
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from routewise.config import Settings
from routewise.observability.logging_config import get_logger

logger = get_logger("routewise.observability.metrics")

_PLACEHOLDER_PREFIXES = ("your_", "change_me", "placeholder", "<")

ROUTEWISE_METRICS_REGISTRY = CollectorRegistry(auto_describe=True)

HTTP_REQUESTS_TOTAL = Counter(
    "routewise_http_requests_total",
    "Total HTTP API requests handled by FastAPI.",
    labelnames=("method", "route", "status_code"),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

HTTP_ERRORS_TOTAL = Counter(
    "routewise_http_errors_total",
    "Total HTTP 4xx and 5xx responses returned by FastAPI.",
    labelnames=("method", "route", "status_class"),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "routewise_http_request_duration_seconds",
    "FastAPI HTTP request latency in seconds.",
    labelnames=("method", "route"),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

TOOL_CALLS_TOTAL = Counter(
    "routewise_tool_calls_total",
    "Total LangGraph agent tool invocations by tool name, status, and mock flag.",
    labelnames=("tool_name", "status", "is_mock"),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

TOOL_DURATION_SECONDS = Histogram(
    "routewise_tool_duration_seconds",
    "Execution latency of agent tools in seconds.",
    labelnames=("tool_name",),
    buckets=(0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

CACHE_EVENTS_TOTAL = Counter(
    "routewise_cache_events_total",
    "Semantic cache lookup outcomes (HIT, MISS, BYPASS_CONTEXTUAL, BYPASS_REQUESTED, DISABLED).",
    labelnames=("result",),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

GUARDRAIL_BLOCKS_TOTAL = Counter(
    "routewise_guardrail_blocks_total",
    "Total requests or responses blocked by input or output guardrails.",
    labelnames=("stage",),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

HITL_REVIEWS_TOTAL = Counter(
    "routewise_hitl_reviews_total",
    "Human-in-the-Loop review lifecycle events (created, approved, rejected).",
    labelnames=("action",),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

LLM_TOKENS_TOTAL = Counter(
    "routewise_llm_tokens_total",
    "Verified LLM token usage reported by the model provider (input vs output).",
    labelnames=("provider", "model", "token_type"),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

LOAD_SHED_TOTAL = Counter(
    "routewise_load_shed_total",
    "Total requests shed by traffic admission control (queue_full, queue_timeout, distributed_busy).",
    labelnames=("reason",),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

CIRCUIT_BREAKER_EVENTS_TOTAL = Counter(
    "routewise_circuit_breaker_events_total",
    "Circuit breaker state transitions and short-circuits per service.",
    labelnames=("service", "event"),
    registry=ROUTEWISE_METRICS_REGISTRY,
)

LLM_ESTIMATED_COST_USD_TOTAL = Counter(
    "routewise_llm_estimated_cost_usd_total",
    "Estimated USD cost for LLM calls where published reference pricing is available.",
    labelnames=("provider", "model"),
    registry=ROUTEWISE_METRICS_REGISTRY,
)


def _is_configured(val: str) -> bool:
    s = (val or "").strip()
    if not s:
        return False
    low = s.lower()
    return not any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def record_http_request(method: str, route: str, status_code: int, duration_seconds: float) -> None:
    safe_method = (method or "GET").upper()[:12]
    safe_route = route or "/unmatched"
    code_str = str(int(status_code))
    HTTP_REQUESTS_TOTAL.labels(method=safe_method, route=safe_route, status_code=code_str).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(method=safe_method, route=safe_route).observe(
        max(0.0, float(duration_seconds))
    )
    if 400 <= status_code < 500:
        HTTP_ERRORS_TOTAL.labels(method=safe_method, route=safe_route, status_class="4xx").inc()
    elif status_code >= 500:
        HTTP_ERRORS_TOTAL.labels(method=safe_method, route=safe_route, status_class="5xx").inc()


def record_tool_call(tool_name: str, status: str, is_mock: bool, duration_ms: float) -> None:
    safe_tool = (tool_name or "unknown")[:48]
    safe_status = (status or "error").lower()[:24]
    mock_str = "true" if is_mock else "false"
    TOOL_CALLS_TOTAL.labels(tool_name=safe_tool, status=safe_status, is_mock=mock_str).inc()
    TOOL_DURATION_SECONDS.labels(tool_name=safe_tool).observe(max(0.0, float(duration_ms) / 1000.0))


def record_cache_event(result: str) -> None:
    safe_res = (result or "UNKNOWN").upper()[:32]
    CACHE_EVENTS_TOTAL.labels(result=safe_res).inc()


def record_guardrail_block(stage: str) -> None:
    safe_stage = "output" if stage == "output" else "input"
    GUARDRAIL_BLOCKS_TOTAL.labels(stage=safe_stage).inc()


def record_hitl_event(action: str) -> None:
    safe_action = (action or "unknown").lower()[:24]
    HITL_REVIEWS_TOTAL.labels(action=safe_action).inc()


def record_load_shed(reason: str) -> None:
    safe_reason = (reason or "unknown").lower()[:32]
    LOAD_SHED_TOTAL.labels(reason=safe_reason).inc()


def record_circuit_breaker_event(service: str, event: str) -> None:
    safe_service = (service or "unknown").lower()[:48]
    safe_event = (event or "unknown").lower()[:32]
    CIRCUIT_BREAKER_EVENTS_TOTAL.labels(service=safe_service, event=safe_event).inc()


def record_llm_estimated_cost(provider: str, model: str, cost_usd: float) -> None:
    if cost_usd > 0:
        LLM_ESTIMATED_COST_USD_TOTAL.labels(
            provider=(provider or "unknown")[:32],
            model=(model or "unknown")[:64],
        ).inc(float(cost_usd))


def extract_and_record_llm_usage(provider: str, model: str, ai_message: Any) -> tuple[int, int]:
    """Extract reliable token counts from a LangChain AIMessage/AIMessageChunk and record them.

    Returns `(input_tokens, output_tokens)` (0, 0 if the provider did not report usage).
    Never guesses or estimates token counts or dollar costs.
    """
    if ai_message is None:
        return 0, 0

    in_tok = 0
    out_tok = 0
    usage = getattr(ai_message, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)

    if in_tok == 0 and out_tok == 0:
        resp_meta = getattr(ai_message, "response_metadata", None)
        if isinstance(resp_meta, dict):
            tu = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
            if isinstance(tu, dict):
                in_tok = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
                out_tok = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)

    safe_prov = (provider or "unknown")[:24]
    safe_model = (model or "unknown")[:64]
    if in_tok > 0:
        LLM_TOKENS_TOTAL.labels(provider=safe_prov, model=safe_model, token_type="input").inc(in_tok)
    if out_tok > 0:
        LLM_TOKENS_TOTAL.labels(provider=safe_prov, model=safe_model, token_type="output").inc(out_tok)
    return in_tok, out_tok


def render_prometheus_text() -> tuple[bytes, str]:
    """Return `(payload_bytes, content_type)` in standard Prometheus text format."""
    return generate_latest(ROUTEWISE_METRICS_REGISTRY), CONTENT_TYPE_LATEST


def _escape_influx_tag(val: str) -> str:
    return (
        str(val)
        .replace("\\", "\\\\")
        .replace(" ", "\\ ")
        .replace(",", "\\,")
        .replace("=", "\\=")
    )


def render_influx_lines(app_env: str = "production") -> str:
    """Serialize all registered Prometheus samples into Influx Line Protocol for Grafana Cloud.

    Uses field name `value` (`measurement,tag=v value=1.0`) so Grafana Cloud Hosted
    Prometheus (Mimir) ingests each series under its exact Prometheus metric name.
    """
    lines: list[str] = []
    env_tag = _escape_influx_tag(app_env or "local")
    for metric in ROUTEWISE_METRICS_REGISTRY.collect():
        for sample in metric.samples:
            if sample.name.endswith("_created"):
                continue
            val = float(sample.value)
            if not math.isfinite(val):
                continue
            tags = ["service=routewise-ai", f"env={env_tag}"]
            for k, v in sorted((sample.labels or {}).items()):
                if v is not None and str(v) != "":
                    tags.append(f"{_escape_influx_tag(k)}={_escape_influx_tag(str(v))}")
            tag_part = ",".join(tags)
            lines.append(f"{sample.name},{tag_part} value={val}")
    return "\n".join(lines)


class GrafanaCloudMetricsPusher:
    """Optional background HTTPS metrics pusher to Grafana Cloud Free Hosted Prometheus."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.push_url = (settings.grafana_cloud_push_url or "").strip()
        self.instance_id = (settings.grafana_cloud_instance_id or "").strip()
        self.api_token = (settings.grafana_cloud_api_token or "").strip()
        self.interval = int(settings.grafana_push_interval_seconds)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_push_ok: bool | None = None
        self.last_error: str = ""

    @property
    def is_configured(self) -> bool:
        return (
            bool(self.settings.metrics_enabled)
            and _is_configured(self.push_url)
            and _is_configured(self.instance_id)
            and _is_configured(self.api_token)
        )

    def push_once(self) -> bool:
        if not self.is_configured:
            return False
        payload = render_influx_lines(app_env=self.settings.app_env)
        if not payload:
            return True
        try:
            resp = httpx.post(
                self.push_url,
                content=payload.encode("utf-8"),
                headers={"Content-Type": "text/plain; charset=utf-8"},
                auth=(self.instance_id, self.api_token),
                timeout=10.0,
            )
            if 200 <= resp.status_code < 300:
                self.last_push_ok = True
                self.last_error = ""
                return True
            self.last_push_ok = False
            self.last_error = f"HTTP {resp.status_code}"
            logger.warning("Grafana Cloud metrics push rejected (%s)", self.last_error)
            return False
        except Exception as exc:
            self.last_push_ok = False
            self.last_error = type(exc).__name__
            logger.warning("Grafana Cloud metrics push failed (%s)", self.last_error)
            return False

    def nudge(self) -> None:
        """Wake the background thread to flush metrics soon after a request completes."""
        if self.is_configured:
            self._wake_event.set()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=self.interval)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            self.push_once()

    def start(self) -> None:
        if not self.is_configured or self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="rw-grafana-push", daemon=True)
        self._thread.start()
        logger.info(
            "Grafana Cloud HTTPS metrics pusher started (interval=%ds)",
            self.interval,
        )

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._wake_event.set()
        self.push_once()
        self._thread.join(timeout=3.0)
        self._thread = None

    def health_summary(self) -> tuple[bool, str]:
        if not self.settings.metrics_enabled:
            return True, "Disabled (METRICS_ENABLED=false)"
        if not self.is_configured:
            return True, "Protected /metrics active (Grafana Cloud push not configured)"
        if self.last_push_ok is False:
            return False, f"Protected /metrics active; Grafana Cloud push degraded ({self.last_error})"
        state = "verified" if self.last_push_ok else "scheduled"
        return True, f"Protected /metrics active + Grafana Cloud HTTPS push ({state}, every {self.interval}s)"
