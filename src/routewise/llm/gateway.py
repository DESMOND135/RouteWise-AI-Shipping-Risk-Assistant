"""Structured LLM Gateway supporting Demo mode, Groq (free tier), Ollama, and optional LiteLLM.

Supported `LLM_PROVIDER` values:
- `demo` (default): Zero model downloads, zero internet, zero API keys. Uses deterministic
  routing and grounded synthesis.
- `groq` (optional hosted free tier): Connects to Groq's OpenAI-compatible endpoint
  (`https://api.groq.com/openai/v1`) with a user-supplied `GROQ_API_KEY` and configurable
  `GROQ_MODEL`. Supports native OpenAI-compatible tool calling (`bind_tools`) AND genuine
  token-by-token streaming (`ChatOpenAI.stream()`), with safe fallback to demo mode on
  missing key, offline network, or `429` limits.
- `ollama`: Connects to a local Ollama server (`http://localhost:11434/v1`).
- `litellm`: Connects to an optional local LiteLLM proxy (`http://localhost:4000/v1`).
- `openai_compatible`: Any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any, Iterator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from routewise.agent.resilience import CircuitBreaker, CircuitOpenError, execute_with_resilience
from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.observability.metrics import (
    extract_and_record_llm_usage,
    record_circuit_breaker_event,
    record_llm_estimated_cost,
)

if TYPE_CHECKING:
    from routewise.agent.budget import ExecutionBudget

logger = get_logger("routewise.llm.gateway")

_PLACEHOLDER_PREFIXES = ("your_", "change_me", "placeholder", "not-needed")
_ALLOWED_TOOLS = {"shipment_tool", "compliance_rag_tool", "weather_tool", "web_search_tool"}
_MAX_SYNTHESIS_CONTEXT_CHARS = 6000

# Published reference pricing (USD per 1M input/output tokens) for optional cost estimation.
# Free-tier or unpriced models return None rather than inventing cost figures.
REFERENCE_MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "gpt-4o-mini": (0.15, 0.60),
}


def estimate_llm_cost_usd(
    model_name: str, input_tokens: int, output_tokens: int
) -> float | None:
    """Return estimated USD cost if reference pricing exists for `model_name`, else None."""
    if input_tokens <= 0 and output_tokens <= 0:
        return 0.0
    key = (model_name or "").strip().lower()
    # Strip optional LiteLLM provider prefix (e.g. "groq/openai/gpt-oss-120b")
    if key.startswith("groq/"):
        key = key[len("groq/") :]
    rates = REFERENCE_MODEL_PRICING_USD_PER_1M.get(key)
    if rates is None:
        return None
    in_rate, out_rate = rates
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 8)


class ProviderRateLimiter:
    """Thread-safe sliding-window (60s) RPM and TPM throttler for LLM providers."""

    def __init__(self, rpm_limit: int = 30, tpm_limit: int = 20000) -> None:
        self.rpm_limit = max(0, int(rpm_limit))
        self.tpm_limit = max(0, int(tpm_limit))
        self._lock = threading.Lock()
        self._req_times: deque[float] = deque()
        self._tok_events: deque[tuple[float, int]] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self._req_times and self._req_times[0] < cutoff:
            self._req_times.popleft()
        while self._tok_events and self._tok_events[0][0] < cutoff:
            self._tok_events.popleft()

    def acquire(self, max_wait_seconds: float = 2.0) -> bool:
        """Reserve one request slot, sleeping briefly if needed; return False if throttled."""
        if self.rpm_limit == 0 and self.tpm_limit == 0:
            return True
        deadline = time.monotonic() + max(0.0, float(max_wait_seconds))
        while True:
            with self._lock:
                now = time.monotonic()
                self._prune(now)
                rpm_ok = self.rpm_limit == 0 or len(self._req_times) < self.rpm_limit
                used_tokens = sum(t for _, t in self._tok_events)
                tpm_ok = self.tpm_limit == 0 or used_tokens < self.tpm_limit
                if rpm_ok and tpm_ok:
                    self._req_times.append(now)
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def record_tokens(self, total_tokens: int) -> None:
        if self.tpm_limit == 0 or total_tokens <= 0:
            return
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            self._tok_events.append((now, int(total_tokens)))


def _is_real_api_key(value: str) -> bool:
    stripped = (value or "").strip()
    if not stripped:
        return False
    lower = stripped.lower()
    return not any(lower.startswith(p) for p in _PLACEHOLDER_PREFIXES)


class _ShipmentArgs(BaseModel):
    shipment_id: str | None = Field(default=None, description="Shipment ID e.g. SHP-2026-1001")
    status: str | None = Field(
        default=None, description="IN_TRANSIT, CUSTOMS_HOLD, DELAYED, BOOKED, or DELIVERED"
    )
    port: str | None = Field(default=None, description="Origin or destination port name")
    product: str | None = Field(
        default=None, description="Dairy product filter e.g. milk, cheese, yoghurt, butter"
    )
    cold_chain_alert_only: bool = Field(
        default=False, description="True to filter dairy shipments with temperature/reefer alerts"
    )


class _ComplianceArgs(BaseModel):
    query: str = Field(..., description="Fictional dairy cold-chain, temperature, or import docs query")


class _WeatherArgs(BaseModel):
    location: str = Field(..., description="Port or sea corridor name e.g. Rotterdam, Hamburg, New York")


class _WebSearchArgs(BaseModel):
    query: str = Field(..., description="Maritime reefer congestion, port delay, or corridor advisory query")


@tool("shipment_tool", args_schema=_ShipmentArgs)
def _planner_shipment_tool(
    shipment_id: str | None = None,
    status: str | None = None,
    port: str | None = None,
    product: str | None = None,
    cold_chain_alert_only: bool = False,
) -> str:
    """Look up tenant-scoped fictional sea-freight dairy shipment records (read-only)."""
    return ""


@tool("compliance_rag_tool", args_schema=_ComplianceArgs)
def _planner_compliance_tool(query: str) -> str:
    """Search fictional maritime dairy cold-chain SOPs, temperature bands, veterinary cert holds, and reefer failure guides."""
    return ""


@tool("weather_tool", args_schema=_WeatherArgs)
def _planner_weather_tool(location: str) -> str:
    """Check marine weather and storm risk for a port."""
    return ""


@tool("web_search_tool", args_schema=_WebSearchArgs)
def _planner_web_search_tool(query: str) -> str:
    """Search maritime advisories, port congestion, canal disruptions, or tariff news."""
    return ""


PLANNER_TOOLS_BY_NAME: dict[str, Any] = {
    "shipment_tool": _planner_shipment_tool,
    "compliance_rag_tool": _planner_compliance_tool,
    "weather_tool": _planner_weather_tool,
    "web_search_tool": _planner_web_search_tool,
}

PLANNER_TOOLS = list(PLANNER_TOOLS_BY_NAME.values())


class LLMGateway:
    """Single point of entry for all LLM calls with routing, fallbacks, throttling, circuit breaker, and cost tracking."""

    def __init__(
        self,
        settings: Settings,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self.provider = settings.llm_provider
        self.fallback_reason: str | None = None
        self._chat_model: Any | None = None
        self._fallback_models: list[tuple[str, Any]] = []
        self.rate_limiter = ProviderRateLimiter(
            rpm_limit=settings.llm_rate_limit_rpm,
            tpm_limit=settings.llm_rate_limit_tpm,
        )
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            service_name="llm_gateway",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
        )

        if self.provider == "groq":
            self.model_name = settings.groq_model
            self.base_url = settings.groq_base_url
            if not _is_real_api_key(settings.groq_api_key):
                self.fallback_reason = "GROQ_API_KEY missing or placeholder; running in safe demo fallback"
                logger.warning(
                    "LLM_PROVIDER=groq selected, but GROQ_API_KEY is missing or placeholder. "
                    "Falling back to offline demo mode without making network calls."
                )
            else:
                self._chat_model = self._build_chat_openai(
                    model=settings.groq_model,
                    base_url=settings.groq_base_url,
                    api_key=settings.groq_api_key,
                )
                self._init_fallback_models(settings.groq_base_url, settings.groq_api_key)
        elif self.provider in ("ollama", "litellm", "openai_compatible"):
            self.model_name = settings.llm_model
            self.base_url = settings.llm_base_url
            api_key = settings.llm_api_key or "not-needed-local"
            self._chat_model = self._build_chat_openai(
                model=settings.llm_model,
                base_url=settings.llm_base_url,
                api_key=api_key,
            )
            self._init_fallback_models(settings.llm_base_url, api_key)
        else:
            self.model_name = "demo-deterministic"
            self.base_url = "local://demo"

    def _init_fallback_models(self, base_url: str, api_key: str) -> None:
        raw = (self.settings.llm_fallback_models or "").strip()
        if not raw:
            return
        for candidate in [m.strip() for m in raw.split(",") if m.strip()]:
            if candidate == self.model_name:
                continue
            client = self._build_chat_openai(model=candidate, base_url=base_url, api_key=api_key)
            if client is not None:
                self._fallback_models.append((candidate, client))

    def _record_usage_and_cost(
        self,
        model_name: str,
        ai_message: Any,
        budget: ExecutionBudget | None = None,
    ) -> None:
        in_tok, out_tok = extract_and_record_llm_usage(self.provider, model_name, ai_message)
        total = in_tok + out_tok
        if total > 0:
            self.rate_limiter.record_tokens(total)
            cost = estimate_llm_cost_usd(model_name, in_tok, out_tok)
            if cost is not None and cost > 0:
                record_llm_estimated_cost(self.provider, model_name, cost)
            if budget is not None:
                budget.record_llm_usage(total_tokens=total, estimated_cost_usd=cost)

    def _build_chat_openai(self, model: str, base_url: str, api_key: str) -> Any | None:
        try:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=1,
                stream_usage=True,
            )
        except Exception as exc:
            self.fallback_reason = f"ChatOpenAI init error ({type(exc).__name__})"
            logger.warning(
                "Could not initialize ChatOpenAI client (%s); using demo fallback.",
                type(exc).__name__,
            )
            return None

    @property
    def is_llm_enabled(self) -> bool:
        return self.provider != "demo" and self._chat_model is not None

    @property
    def effective_mode(self) -> str:
        if self.provider == "demo":
            return "demo"
        if not self.is_llm_enabled:
            return f"demo({self.provider}_unconfigured)"
        return f"{self.provider}:{self.model_name}"

    def _plan_with_native_tool_calling(
        self,
        question: str,
        conversation_summary: str,
        known_shipment_ids: list[str],
        allowed_tools: list[str] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> list[dict[str, Any]]:
        """Use OpenAI-compatible `bind_tools` function calling with dynamically filtered tools."""
        active_names = [t for t in (allowed_tools or list(_ALLOWED_TOOLS)) if t in _ALLOWED_TOOLS]
        if not active_names:
            return []
        bound_tools = [PLANNER_TOOLS_BY_NAME[n] for n in active_names]

        system_prompt = (
            "You are the RouteWise AI maritime dairy cold-chain shipping risk orchestrator. "
            "Call all tools needed (up to 4 in parallel in one turn) to answer questions about "
            "fictional sea-freight dairy shipments (milk, cheese, yoghurt, butter), cold-chain "
            "storage temperature & compliance SOPs, port weather, or maritime reefer advisories. "
            "If the user asks about cold-chain temperature rules, excursions, reefer failure, "
            "veterinary/customs holds, or documentation, include compliance_rag_tool. "
            "If the message is just a greeting, small talk, or thank-you that needs no tools, "
            "do NOT call any tools."
        )
        user_prompt = (
            f"Prior summary: {(conversation_summary or 'None')[:400]}\n"
            f"Known shipment IDs: {known_shipment_ids[:3]}\n"
            f"Message: {question}"
        )
        bound = self._chat_model.bind_tools(bound_tools, tool_choice="auto")
        resp = execute_with_resilience(
            lambda: bound.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            ),
            service_name="llm_gateway",
            breaker=self.circuit_breaker,
            budget=budget,
            max_retries=min(1, self.settings.max_tool_retries),
            base_delay_seconds=self.settings.retry_base_delay_seconds,
            max_delay_seconds=self.settings.retry_max_delay_seconds,
        )
        self._record_usage_and_cost(self.model_name, resp, budget=budget)
        raw_calls = getattr(resp, "tool_calls", None) or []
        plan: list[dict[str, Any]] = []
        allowed_set = set(active_names)
        for tc in raw_calls[: self.settings.max_agent_steps]:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
            if name in allowed_set:
                plan.append({"tool": name, "args": dict(args or {})})
        return plan

    def _plan_with_json_prompt(
        self,
        question: str,
        conversation_summary: str,
        known_shipment_ids: list[str],
        allowed_tools: list[str] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> list[dict[str, Any]] | None:
        """JSON-array tool planning fallback for models without native function calling."""
        active_names = [t for t in (allowed_tools or list(_ALLOWED_TOOLS)) if t in _ALLOWED_TOOLS]
        if not active_names:
            return []
        tool_descriptions = {
            "shipment_tool": "shipment_tool: args {shipment_id?: str, status?: str, port?: str, product?: str, cold_chain_alert_only?: bool}",
            "compliance_rag_tool": "compliance_rag_tool: args {query: str}",
            "weather_tool": "weather_tool: args {location: str}",
            "web_search_tool": "web_search_tool: args {query: str}",
        }
        listed = "\n".join(f"- {tool_descriptions[n]}" for n in active_names)
        system_prompt = (
            "You are the RouteWise AI single orchestrator planner for maritime dairy cold-chain shipping. "
            "Select which tools are needed to answer the user's message. "
            f"Available tools:\n{listed}\n"
            "Respond ONLY with a valid JSON array of objects, or [] if no tools are needed "
            "(such as for greetings or small talk). Choose at most 4 tool calls. No markdown prose."
        )
        user_prompt = (
            f"Conversation summary: {(conversation_summary or 'None')[:400]}\n"
            f"Previously discussed shipment IDs: {known_shipment_ids[:3]}\n"
            f"User message: {question}"
        )
        resp = execute_with_resilience(
            lambda: self._chat_model.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            ),
            service_name="llm_gateway",
            breaker=self.circuit_breaker,
            budget=budget,
            max_retries=min(1, self.settings.max_tool_retries),
            base_delay_seconds=self.settings.retry_base_delay_seconds,
            max_delay_seconds=self.settings.retry_max_delay_seconds,
        )
        self._record_usage_and_cost(self.model_name, resp, budget=budget)
        content = str(getattr(resp, "content", "") or "").strip()
        match = re.search(r"\[.*\]", content, flags=re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        allowed_set = set(active_names)
        if isinstance(parsed, list):
            valid = [
                item
                for item in parsed
                if isinstance(item, dict) and item.get("tool") in allowed_set
            ]
            return valid[:4]
        return None

    def plan_tools_with_llm(
        self,
        question: str,
        conversation_summary: str,
        known_shipment_ids: list[str],
        allowed_tools: list[str] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> list[dict[str, Any]] | None:
        """Plan tools using native tool calling (Groq/LiteLLM) or JSON prompting."""
        if not self.is_llm_enabled:
            return None
        if not self.rate_limiter.acquire(max_wait_seconds=1.0):
            logger.warning(
                "LLM provider rate limit reached during planning; falling back to deterministic router.",
                extra={"event": "llm_rate_limited"},
            )
            return None

        if self.provider in ("groq", "litellm") and self.settings.groq_enable_native_tool_calling:
            try:
                return self._plan_with_native_tool_calling(
                    question,
                    conversation_summary,
                    known_shipment_ids,
                    allowed_tools=allowed_tools,
                    budget=budget,
                )
            except CircuitOpenError:
                record_circuit_breaker_event("llm_gateway", "short_circuit")
                return None
            except Exception as exc:
                logger.warning(
                    "Native tool calling failed (%s); falling back to JSON/deterministic planner.",
                    type(exc).__name__,
                    extra={"event": "llm_planning_failed", "error_type": type(exc).__name__},
                )

        try:
            return self._plan_with_json_prompt(
                question,
                conversation_summary,
                known_shipment_ids,
                allowed_tools=allowed_tools,
                budget=budget,
            )
        except CircuitOpenError:
            record_circuit_breaker_event("llm_gateway", "short_circuit")
            return None
        except Exception as exc:
            logger.warning(
                "LLM tool planning failed (%s); falling back to deterministic router.",
                type(exc).__name__,
                extra={"event": "llm_planning_failed", "error_type": type(exc).__name__},
            )
            return None

    def _build_synthesis_messages(
        self,
        question: str,
        conversation_summary: str,
        tool_context: str,
    ) -> list[Any]:
        if not tool_context.strip():
            system_prompt = (
                "You are RouteWise AI, a helpful maritime dairy cold-chain shipping risk assistant. "
                "You have strictly READ-ONLY access to shipment records: you CANNOT delete, update, "
                "modify, or insert shipment records, and you CANNOT ask for verification codes or "
                "promise to forward or initiate write/deletion requests. If a user asks to delete, "
                "update, or insert a shipment, clearly refuse and state that access is read-only. "
                "Otherwise respond naturally, concisely, and politely, and briefly mention that you "
                "can help with fictional sea-freight dairy shipments (milk, cheese, yoghurt, butter), "
                "cold-chain SOPs, port weather, and maritime advisories. Do not mention internal tools."
            )
            user_prompt = (
                f"Conversation Summary:\n{conversation_summary}\n\nUser Message: {question}"
                if conversation_summary.strip()
                else question
            )
            return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

        trimmed_context = tool_context[:_MAX_SYNTHESIS_CONTEXT_CHARS]
        system_prompt = (
            "You are RouteWise AI, a maritime dairy cold-chain shipping risk assistant. "
            "Ground your answer ONLY in the retrieved tool outputs provided below. "
            "You have strictly READ-ONLY access to shipment records: NEVER claim you can delete, "
            "update, modify, or insert records, NEVER ask for verification codes to perform edits, "
            "and NEVER promise to forward deletion or modification requests. "
            "Highlight product type, quantity, required vs. current temperature, cold-chain "
            "status, ETA, and potential risks (excursions, delays, reefer failure) when present. "
            "Cite compliance documents explicitly as [DocumentName.pdf, p. X]. "
            "Clearly note that all sample dairy shipment records, compliance SOPs, and simulated "
            "weather/web feeds are fictional and not real regulatory or legal advice. "
            "If the retrieved compliance documents do not contain enough information, state that clearly."
        )
        user_prompt = (
            f"Conversation summary: {(conversation_summary or 'None')[:400]}\n\n"
            f"User question: {question}\n\n"
            f"Retrieved tool outputs:\n{trimmed_context}"
        )
        return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    def synthesize_with_llm(
        self,
        question: str,
        conversation_summary: str,
        tool_context: str,
        budget: ExecutionBudget | None = None,
    ) -> str | None:
        """Generate a complete grounded answer with fallback models, throttling, and circuit breaker."""
        if not self.is_llm_enabled:
            return None
        if not self.rate_limiter.acquire(max_wait_seconds=1.5):
            logger.warning(
                "LLM provider rate limit reached during synthesis; using grounded fallback.",
                extra={"event": "llm_rate_limited"},
            )
            return None
        messages = self._build_synthesis_messages(question, conversation_summary, tool_context)
        candidates = [(self.model_name, self._chat_model), *self._fallback_models]
        for idx, (m_name, client) in enumerate(candidates):
            try:
                resp = execute_with_resilience(
                    lambda c=client: c.invoke(messages),
                    service_name="llm_gateway",
                    breaker=self.circuit_breaker,
                    budget=budget,
                    max_retries=min(1, self.settings.max_tool_retries) if idx == 0 else 0,
                    base_delay_seconds=self.settings.retry_base_delay_seconds,
                    max_delay_seconds=self.settings.retry_max_delay_seconds,
                )
                self._record_usage_and_cost(m_name, resp, budget=budget)
                text = str(getattr(resp, "content", "") or "").strip()
                if text:
                    return text
            except CircuitOpenError:
                record_circuit_breaker_event("llm_gateway", "short_circuit")
                logger.warning(
                    "LLM synthesis short-circuited by open circuit breaker.",
                    extra={"event": "circuit_breaker_short_circuited"},
                )
                return None
            except Exception as exc:
                logger.warning(
                    "LLM synthesis failed on model=%s (%s); trying fallback.",
                    m_name,
                    type(exc).__name__,
                    extra={"event": "llm_synthesis_failed", "error_type": type(exc).__name__},
                )
        return None

    def stream_synthesize_with_llm(
        self,
        question: str,
        conversation_summary: str,
        tool_context: str,
        budget: ExecutionBudget | None = None,
    ) -> Iterator[str]:
        """Genuinely stream tokens directly from the LLM provider (with circuit breaker & throttling)."""
        if not self.is_llm_enabled:
            return
        allowed, retry_after = self.circuit_breaker.allow_request()
        if not allowed:
            record_circuit_breaker_event("llm_gateway", "short_circuit")
            raise CircuitOpenError("llm_gateway", retry_after)
        if not self.rate_limiter.acquire(max_wait_seconds=1.5):
            raise RuntimeError("LLM provider rate limit exceeded")
        messages = self._build_synthesis_messages(question, conversation_summary, tool_context)
        try:
            for chunk in self._chat_model.stream(messages):
                self._record_usage_and_cost(self.model_name, chunk, budget=budget)
                piece = getattr(chunk, "content", "")
                if isinstance(piece, str) and piece:
                    yield piece
            self.circuit_breaker.record_success()
        except Exception:
            self.circuit_breaker.record_failure()
            raise

    def health_check(self) -> tuple[bool, str]:
        if self.provider == "demo":
            return True, "Active (demo mode — deterministic routing & grounded synthesis, zero API cost)"
        if not self.is_llm_enabled:
            return True, f"Fallback to demo ({self.fallback_reason})"
        if self.provider == "groq":
            return (
                True,
                f"Configured (groq free-tier hosted, model={self.model_name}, "
                f"native_tool_calling={self.settings.groq_enable_native_tool_calling})",
            )
        return True, f"Configured ({self.provider}, model={self.model_name}, base_url={self.base_url})"
