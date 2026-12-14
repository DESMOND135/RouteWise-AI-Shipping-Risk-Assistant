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
from typing import Any, Iterator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.observability.metrics import extract_and_record_llm_usage

logger = get_logger("routewise.llm.gateway")

_PLACEHOLDER_PREFIXES = ("your_", "change_me", "placeholder", "not-needed")
_ALLOWED_TOOLS = {"shipment_tool", "compliance_rag_tool", "weather_tool", "web_search_tool"}
_MAX_SYNTHESIS_CONTEXT_CHARS = 6000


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


PLANNER_TOOLS = [
    _planner_shipment_tool,
    _planner_compliance_tool,
    _planner_weather_tool,
    _planner_web_search_tool,
]


class LLMGateway:
    """Single point of entry for all LLM calls (planner, synthesizer, and token streaming)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.llm_provider
        self.fallback_reason: str | None = None
        self._chat_model: Any | None = None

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
        elif self.provider in ("ollama", "litellm", "openai_compatible"):
            self.model_name = settings.llm_model
            self.base_url = settings.llm_base_url
            self._chat_model = self._build_chat_openai(
                model=settings.llm_model,
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key or "not-needed-local",
            )
        else:
            self.model_name = "demo-deterministic"
            self.base_url = "local://demo"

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
    ) -> list[dict[str, Any]]:
        """Use OpenAI-compatible `bind_tools` function calling.

        Returns an empty list `[]` when the model intentionally chooses NO tools
        (for example, on greetings or general small talk). Raises on API error so
        callers can distinguish intentional no-tool decisions from failures.
        """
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
        bound = self._chat_model.bind_tools(PLANNER_TOOLS, tool_choice="auto")
        resp = bound.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        extract_and_record_llm_usage(self.provider, self.model_name, resp)
        raw_calls = getattr(resp, "tool_calls", None) or []
        plan: list[dict[str, Any]] = []
        for tc in raw_calls[: self.settings.max_agent_steps]:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
            if name in _ALLOWED_TOOLS:
                plan.append({"tool": name, "args": dict(args or {})})
        return plan

    def _plan_with_json_prompt(
        self,
        question: str,
        conversation_summary: str,
        known_shipment_ids: list[str],
    ) -> list[dict[str, Any]] | None:
        """JSON-array tool planning fallback for models without native function calling.

        Returns `[]` when the model explicitly returns an empty JSON array `[]`,
        and `None` only when parsing fails.
        """
        system_prompt = (
            "You are the RouteWise AI single orchestrator planner for maritime dairy cold-chain shipping. "
            "Select which tools are needed to answer the user's message. "
            "Available tools:\n"
            "1. shipment_tool: args {shipment_id?: str, status?: str, port?: str, product?: str, cold_chain_alert_only?: bool}\n"
            "2. compliance_rag_tool: args {query: str}\n"
            "3. weather_tool: args {location: str}\n"
            "4. web_search_tool: args {query: str}\n"
            "Respond ONLY with a valid JSON array of objects, or [] if no tools are needed "
            "(such as for greetings or small talk). Choose at most 4 tool calls. No markdown prose."
        )
        user_prompt = (
            f"Conversation summary: {(conversation_summary or 'None')[:400]}\n"
            f"Previously discussed shipment IDs: {known_shipment_ids[:3]}\n"
            f"User message: {question}"
        )
        resp = self._chat_model.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        content = str(getattr(resp, "content", "") or "").strip()
        match = re.search(r"\[.*\]", content, flags=re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        if isinstance(parsed, list):
            valid = [
                item
                for item in parsed
                if isinstance(item, dict) and item.get("tool") in _ALLOWED_TOOLS
            ]
            return valid[:4]
        return None

    def plan_tools_with_llm(
        self,
        question: str,
        conversation_summary: str,
        known_shipment_ids: list[str],
    ) -> list[dict[str, Any]] | None:
        """Plan tools using native tool calling (Groq) or JSON prompting.

        Returns:
            list[dict]: Valid tool plan (may be `[]` when the LLM intentionally chose zero tools).
            None: LLM disabled or call/parse failed (caller should fall back to deterministic router).
        """
        if not self.is_llm_enabled:
            return None

        if self.provider == "groq" and self.settings.groq_enable_native_tool_calling:
            try:
                return self._plan_with_native_tool_calling(
                    question, conversation_summary, known_shipment_ids
                )
            except Exception as exc:
                logger.warning(
                    "Groq native tool calling failed (%s); falling back to JSON/deterministic planner.",
                    type(exc).__name__,
                    extra={"event": "llm_planning_failed", "error_type": type(exc).__name__},
                )

        try:
            return self._plan_with_json_prompt(question, conversation_summary, known_shipment_ids)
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
    ) -> str | None:
        """Generate a complete grounded answer (non-streaming). Returns None on failure."""
        if not self.is_llm_enabled:
            return None
        messages = self._build_synthesis_messages(question, conversation_summary, tool_context)
        try:
            resp = self._chat_model.invoke(messages)
            extract_and_record_llm_usage(self.provider, self.model_name, resp)
            text = str(getattr(resp, "content", "") or "").strip()
            return text or None
        except Exception as exc:
            logger.warning(
                "LLM synthesis failed (%s); falling back to structured grounded synthesis.",
                type(exc).__name__,
                extra={"event": "llm_synthesis_failed", "error_type": type(exc).__name__},
            )
            return None

    def stream_synthesize_with_llm(
        self,
        question: str,
        conversation_summary: str,
        tool_context: str,
    ) -> Iterator[str]:
        """Genuinely stream tokens directly from the LLM provider (e.g. Groq SSE)."""
        if not self.is_llm_enabled:
            return
        messages = self._build_synthesis_messages(question, conversation_summary, tool_context)
        for chunk in self._chat_model.stream(messages):
            extract_and_record_llm_usage(self.provider, self.model_name, chunk)
            piece = getattr(chunk, "content", "")
            if isinstance(piece, str) and piece:
                yield piece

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
