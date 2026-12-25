"""Single-agent LangGraph StateGraph orchestrator for RouteWise AI.

Architecture notes:
- This is intentionally ONE orchestrator agent (NOT a multi-agent system).
- Full LangGraph workflow (`run` — non-streaming):
      START
        -> guardrail_in      (input validation, injection check, PII redaction)
        -> cache_lookup      (tenant/user-isolated semantic cache + follow-up bypass)
        -> plan_tools        (LLM native tool planner when enabled, else deterministic router;
                              conversational greetings return `[]` so zero tools are called)
        -> execute_tool_step (bounded loop with MAX_AGENT_STEPS & TOOL_TIMEOUT_SECONDS)
        -> synthesize        (grounded LLM or deterministic synthesis with [doc, p. X] citations)
        -> hitl_assess       (risk triggers -> local HITL review queue; skipped if no tools triggered risk)
        -> guardrail_out     (runs on BOTH fresh AND cached responses!)
        -> persist_and_cache (PostgreSQL/SQLite full history, summary, state snapshot, cache write)
      END
- Streaming workflow (`run_stream` — SSE):
  Runs a compiled pre-synthesis LangGraph subgraph (`guardrail_in -> cache_lookup ->
  plan_tools -> execute_tool_step`), then genuinely streams model tokens via
  `LLMGateway.stream_synthesize_with_llm()` with incremental PII scrubbing per chunk,
  followed by full-answer `guardrail_out`, `hitl_assess`, and `persist_and_cache`.
"""

from __future__ import annotations

import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import TYPE_CHECKING, Any, Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from routewise.agent.budget import ExecutionBudget
from routewise.agent.checkpointer import CheckpointerManager
from routewise.agent.clarification import (
    ClarificationRepository,
    ClarificationStateError,
    build_clarification_fields,
    detect_clarification_need,
)
from routewise.agent.resilience import (
    CircuitBreakerRegistry,
    CircuitOpenError,
    execute_with_resilience,
)
from routewise.agent.tool_filter import filter_candidate_tools
from routewise.cache.semantic_cache import (
    ALL_COMPLIANCE_DOCS_TAG,
    ALL_SHIPMENTS_TAG,
    SemanticCache,
    resolve_cache_ttl_seconds,
)
from routewise.config import Settings
from routewise.hitl.review_queue import HitlReviewQueue
from routewise.llm.gateway import LLMGateway
from routewise.observability.logging_config import get_logger
from routewise.observability.metrics import (
    record_cache_event,
    record_circuit_breaker_event,
    record_guardrail_block,
    record_tool_call,
)
from routewise.observability.tracing import langsmith_run_context, trace_span
from routewise.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    ClarificationPrompt,
    ClarificationResumeRequest,
    GuardrailReport,
    HitlReviewSummary,
    ToolCallTrace,
)
from routewise.security.guardrails import (
    check_input,
    check_output,
    redact_pii,
    validate_identifier,
)
from routewise.storage.conversation_repo import ConversationRepository
from routewise.tools.compliance_tool import ComplianceRAGTool
from routewise.tools.shipment_tool import ShipmentTool
from routewise.tools.weather_tool import WeatherTool
from routewise.tools.web_search_tool import WebSearchTool

if TYPE_CHECKING:
    from routewise.observability.event_logger import ApplicationEventLogger

logger = get_logger("routewise.agent.orchestrator")

_SHIPMENT_ID_RE = re.compile(r"\bSHP-\d{4}-\d{4}\b", re.IGNORECASE)
_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"(?:hi|hello|hey|yo|greetings|howdy)(?:\s+(?:there|routewise|assistant|bot))?"
    r"(?:[\s,!?.]+(?:how\s+are\s+you(?:\s+doing)?|what'?s\s+up|how'?s\s+it\s+going))?"
    r"|good\s+(?:morning|afternoon|evening)"
    r"|how\s+are\s+you(?:\s+doing)?"
    r"|(?:thanks|thank\s+you|thx)(?:\s+(?:so\s+much|a\s+lot|very\s+much))?"
    r"|(?:bye|goodbye|see\s+you)"
    r")[\s!?.]*$",
    re.IGNORECASE,
)
_KNOWN_PORTS = [
    "rotterdam",
    "auckland",
    "piraeus",
    "cork",
    "genoa",
    "los angeles",
    "long beach",
    "hamburg",
    "singapore",
    "new york",
    "antwerp",
]
_DAIRY_PRODUCTS = ["milk", "cheese", "gouda", "mozzarella", "yoghurt", "yogurt", "butter"]


# Shown to the user whenever the configured AI model fails and we fall back to a
# grounded answer built directly from the tool results (no AI summarisation).
LLM_UNAVAILABLE_NOTICE = (
    "> **Notice:** The AI model is temporarily unavailable (for example a rate limit "
    "or network error). The answer below was assembled directly from the retrieved "
    "fictional records and documents without AI summarisation. Please try again shortly."
)


def is_greeting_or_smalltalk(text: str) -> bool:
    """Return True for pure greetings/pleasantries that should not invoke domain tools."""
    return bool(_GREETING_RE.match((text or "").strip()))


class OrchestratorState(TypedDict, total=False):
    request_id: str
    tenant_id: str
    user_id: str
    conversation_id: str
    raw_question: str
    sanitized_question: str
    bypass_cache: bool
    has_prior_turns: bool
    conversation_summary: str
    prior_agent_state: dict[str, Any]

    # Guardrails
    input_allowed: bool
    input_flags: list[str]
    output_flags: list[str]
    pii_redacted: bool
    refusal_message: str

    # Cache
    cache_status: str
    cache_similarity: float | None
    cache_hit_payload: dict[str, Any] | None

    # Planning & bounded tool execution
    planned_tools: list[dict[str, Any]]
    next_tool_index: int
    step_count: int
    tool_traces: list[dict[str, Any]]
    tool_errors: list[str]
    shipment_results: list[dict[str, Any]]
    referenced_shipment_ids: list[str]
    rag_result: dict[str, Any] | None
    weather_results: list[dict[str, Any]]
    web_results: list[dict[str, Any]]

    # Synthesis, HITL, durability & budget
    mode: str
    draft_answer: str
    final_answer: str
    citations: list[dict[str, Any]]
    hitl_summary: dict[str, Any]
    clarification: dict[str, Any] | None
    started_at: float
    llm_degraded: bool
    budget_exhausted_reason: str | None
    filtered_tools: list[str]
    tool_filter_mode: str
    hitl_recorded: bool
    persisted: bool
    checkpoint_thread_id: str


class RouteWiseOrchestrator:
    """Single-agent LangGraph orchestrator wiring tools, RAG, cache, guardrails, and persistence."""

    def __init__(
        self,
        settings: Settings,
        shipment_tool: ShipmentTool,
        compliance_tool: ComplianceRAGTool,
        weather_tool: WeatherTool,
        web_search_tool: WebSearchTool,
        conversation_repo: ConversationRepository,
        semantic_cache: SemanticCache,
        hitl_queue: HitlReviewQueue,
        llm_gateway: LLMGateway,
        event_logger: ApplicationEventLogger | None = None,
        checkpointer: CheckpointerManager | None = None,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        clarification_repo: ClarificationRepository | None = None,
    ) -> None:
        self.settings = settings
        self.shipment_tool = shipment_tool
        self.compliance_tool = compliance_tool
        self.weather_tool = weather_tool
        self.web_search_tool = web_search_tool
        self.conversation_repo = conversation_repo
        self.semantic_cache = semantic_cache
        self.hitl_queue = hitl_queue
        self.llm_gateway = llm_gateway
        self.event_logger = event_logger
        self.checkpointer = checkpointer
        self.clarification_repo = clarification_repo
        self.circuit_breakers = circuit_breakers or CircuitBreakerRegistry(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
        )
        self._active_budgets: dict[str, ExecutionBudget] = {}
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rw-tool")
        self._graph = self._build_graph()
        self._prep_graph = self._build_prep_graph()

    def _new_budget(self, request_id: str) -> ExecutionBudget:
        b = ExecutionBudget(
            max_agent_steps=self.settings.max_agent_steps,
            max_tool_calls=self.settings.max_tool_calls,
            max_tool_retries=self.settings.max_tool_retries,
            max_wall_time_seconds=self.settings.max_request_time_seconds,
            max_tokens=self.settings.max_request_tokens,
            max_cost_usd=self.settings.max_request_cost_usd,
        )
        self._active_budgets[request_id] = b
        return b

    def _get_budget(self, state: OrchestratorState) -> ExecutionBudget:
        rid = state.get("request_id") or "default"
        b = self._active_budgets.get(rid)
        if b is None:
            b = self._new_budget(rid)
        return b

    def _build_graph(self):
        """Full non-streaming LangGraph StateGraph (compiled with durable checkpointer when enabled)."""
        graph = StateGraph(OrchestratorState)
        graph.add_node("guardrail_in", self._node_guardrail_in)
        graph.add_node("cache_lookup", self._node_cache_lookup)
        graph.add_node("plan_tools", self._node_plan_tools)
        graph.add_node("execute_tool_step", self._node_execute_tool_step)
        graph.add_node("synthesize", self._node_synthesize)
        graph.add_node("hitl_assess", self._node_hitl_assess)
        graph.add_node("guardrail_out", self._node_guardrail_out)
        graph.add_node("persist_and_cache", self._node_persist_and_cache)

        graph.add_edge(START, "guardrail_in")
        graph.add_conditional_edges(
            "guardrail_in",
            self._route_after_guardrail_in,
            {"blocked": "persist_and_cache", "ok": "cache_lookup"},
        )
        graph.add_conditional_edges(
            "cache_lookup",
            self._route_after_cache,
            # IMPORTANT: Cached hits STILL go through guardrail_out before returning!
            {"hit": "guardrail_out", "miss": "plan_tools"},
        )
        graph.add_conditional_edges(
            "plan_tools",
            self._route_after_plan,
            {"execute": "execute_tool_step", "synthesize": "synthesize"},
        )
        graph.add_conditional_edges(
            "execute_tool_step",
            self._route_after_tool_step,
            {"more_tools": "execute_tool_step", "done": "synthesize"},
        )
        graph.add_edge("synthesize", "hitl_assess")
        graph.add_edge("hitl_assess", "guardrail_out")
        graph.add_edge("guardrail_out", "persist_and_cache")
        graph.add_edge("persist_and_cache", END)
        saver = self.checkpointer.saver if self.checkpointer is not None else None
        return graph.compile(checkpointer=saver)

    def _build_prep_graph(self):
        """Pre-synthesis LangGraph subgraph used by `run_stream` before genuine token streaming."""
        graph = StateGraph(OrchestratorState)
        graph.add_node("guardrail_in", self._node_guardrail_in)
        graph.add_node("cache_lookup", self._node_cache_lookup)
        graph.add_node("plan_tools", self._node_plan_tools)
        graph.add_node("execute_tool_step", self._node_execute_tool_step)

        graph.add_edge(START, "guardrail_in")
        graph.add_conditional_edges(
            "guardrail_in",
            self._route_after_guardrail_in,
            {"blocked": END, "ok": "cache_lookup"},
        )
        graph.add_conditional_edges(
            "cache_lookup",
            self._route_after_cache,
            {"hit": END, "miss": "plan_tools"},
        )
        graph.add_conditional_edges(
            "plan_tools",
            self._route_after_plan,
            {"execute": "execute_tool_step", "synthesize": END},
        )
        graph.add_conditional_edges(
            "execute_tool_step",
            self._route_after_tool_step,
            {"more_tools": "execute_tool_step", "done": END},
        )
        return graph.compile()

    # ------------------------------------------------------------------
    # Conditional routers
    # ------------------------------------------------------------------
    @staticmethod
    def _route_after_guardrail_in(state: OrchestratorState) -> str:
        return "ok" if state.get("input_allowed", False) else "blocked"

    @staticmethod
    def _route_after_cache(state: OrchestratorState) -> str:
        return "hit" if state.get("cache_status") == "HIT" else "miss"

    @staticmethod
    def _route_after_plan(state: OrchestratorState) -> str:
        planned = state.get("planned_tools") or []
        return "execute" if planned else "synthesize"

    def _route_after_tool_step(self, state: OrchestratorState) -> str:
        if state.get("budget_exhausted_reason"):
            return "done"
        idx = state.get("next_tool_index", 0)
        planned = state.get("planned_tools") or []
        steps = state.get("step_count", 0)
        max_steps = min(self.settings.max_agent_steps, self.settings.max_tool_calls)
        if idx < len(planned) and steps < max_steps:
            return "more_tools"
        return "done"

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------
    def _node_guardrail_in(self, state: OrchestratorState) -> dict[str, Any]:
        prior_state = state.get("prior_agent_state") or {}
        prior_ids = list(prior_state.get("last_shipment_ids") or [])
        res = check_input(
            state["raw_question"],
            tenant_id=state["tenant_id"],
            prior_shipment_ids=prior_ids,
            has_prior_turns=bool(state.get("has_prior_turns", False)),
        )
        if not res.allowed:
            record_guardrail_block("input")
            record_cache_event("DISABLED")
            mentioned_ids = [m.upper() for m in _SHIPMENT_ID_RE.findall(res.sanitized_text)]
            logger.warning(
                "Input blocked by guardrails: flags=%s",
                res.flags,
                extra={
                    "request_id": state["request_id"],
                    "tenant_id": state["tenant_id"],
                    "event": "guardrail_in_blocked",
                },
            )
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="guardrail",
                    event_type="guardrail_input_blocked",
                    severity="WARNING",
                    request_id=state["request_id"],
                    tenant_id=state["tenant_id"],
                    user_id=state["user_id"],
                    message=f"Input blocked by guardrails (flags={res.flags}).",
                    details={"flags": list(res.flags), "pii_redacted": bool(res.pii_redacted)},
                )
            return {
                "input_allowed": False,
                "input_flags": res.flags,
                "pii_redacted": res.pii_redacted,
                "sanitized_question": res.sanitized_text,
                "final_answer": res.refusal_message,
                "referenced_shipment_ids": mentioned_ids or prior_ids,
                "cache_status": "DISABLED",
                "mode": self.llm_gateway.effective_mode,
                "hitl_summary": HitlReviewSummary().model_dump(),
            }
        return {
            "input_allowed": True,
            "input_flags": res.flags,
            "pii_redacted": res.pii_redacted,
            "sanitized_question": res.sanitized_text,
        }

    def _node_cache_lookup(self, state: OrchestratorState) -> dict[str, Any]:
        lookup = self.semantic_cache.lookup(
            tenant_id=state["tenant_id"],
            user_id=state["user_id"],
            question=state["sanitized_question"],
            has_prior_turns=state.get("has_prior_turns", False),
            bypass_requested=state.get("bypass_cache", False),
        )
        record_cache_event(lookup.status)
        if lookup.hit and lookup.payload:
            payload = lookup.payload
            return {
                "cache_status": "HIT",
                "cache_similarity": lookup.similarity,
                "cache_hit_payload": payload,
                "draft_answer": payload.get("answer", ""),
                "citations": payload.get("citations", []),
                "tool_traces": payload.get("tool_calls", []),
                "referenced_shipment_ids": payload.get("referenced_shipment_ids", []),
                "hitl_summary": payload.get("hitl", HitlReviewSummary().model_dump()),
                "mode": payload.get("mode", self.llm_gateway.effective_mode),
            }
        return {
            "cache_status": lookup.status,
            "cache_similarity": lookup.similarity,
            "cache_hit_payload": None,
        }

    def _deterministic_plan(self, question: str, prior_state: dict[str, Any]) -> list[dict[str, Any]]:
        """Transparent rule/keyword router used in DEMO mode (or if LLM planning fails)."""
        if is_greeting_or_smalltalk(question):
            return []

        q_lower = question.lower()
        plan: list[dict[str, Any]] = []

        # 1. Detect explicit or prior-turn shipment IDs
        shp_matches = [m.upper() for m in _SHIPMENT_ID_RE.findall(question)]
        prior_shipments = list(prior_state.get("last_shipment_ids") or [])
        prior_ports = list(prior_state.get("last_ports") or [])

        wants_shipment = bool(shp_matches) or any(
            kw in q_lower
            for kw in (
                "shipment",
                "shipments",
                "cargo",
                "vessel",
                "eta",
                "status",
                "hold",
                "delayed",
                "reefer",
                "excursion",
                "compressor",
                "cold-chain",
                "cold chain",
                "milk",
                "cheese",
                "gouda",
                "mozzarella",
                "yoghurt",
                "yogurt",
                "butter",
                "dairy",
                "my orders",
                "list all",
            )
        )

        # Follow-up pronoun referencing a prior shipment
        is_followup_ref = (
            not shp_matches
            and bool(prior_shipments)
            and bool(re.search(r"\b(it|its|that|this|there)\b", q_lower))
        )

        # Pure policy/SOP questions about dairy temperature bands or rules shouldn't dump shipment tables unless asked
        asks_policy_only = (
            not shp_matches
            and not is_followup_ref
            and any(
                phrase in q_lower
                for phrase in (
                    "what temperature",
                    "storage temperature",
                    "what documents",
                    "what steps",
                    "what actions",
                    "how do we resolve",
                    "protocol",
                    "sop",
                    "rules for",
                    "policy",
                    "band",
                    "threshold",
                )
            )
            and not any(w in q_lower for w in ("shipment", "shipments", "list", "show", "active", "status", "eta"))
        )

        if shp_matches:
            for sid in shp_matches[:2]:
                plan.append({"tool": "shipment_tool", "args": {"shipment_id": sid}})
        elif is_followup_ref:
            plan.append({"tool": "shipment_tool", "args": {"shipment_id": prior_shipments[0]}})
        elif wants_shipment and not asks_policy_only:
            status_filter = None
            if "hold" in q_lower:
                status_filter = "CUSTOMS_HOLD"
            elif "delay" in q_lower:
                status_filter = "DELAYED"
            elif "transit" in q_lower:
                status_filter = "IN_TRANSIT"
            elif "deliver" in q_lower:
                status_filter = "DELIVERED"
            elif "book" in q_lower:
                status_filter = "BOOKED"

            matched_port = next((p for p in _KNOWN_PORTS if p in q_lower), None)
            matched_product = next((p for p in _DAIRY_PRODUCTS if p in q_lower), None)
            if matched_product == "yogurt":
                matched_product = "yoghurt"
            cold_chain_alert_only = any(
                w in q_lower
                for w in ("excursion", "alert", "breach", "compressor", "fault", "spoilage")
            )
            plan.append(
                {
                    "tool": "shipment_tool",
                    "args": {
                        "status": status_filter,
                        "port": matched_port,
                        "product": matched_product,
                        "cold_chain_alert_only": cold_chain_alert_only,
                    },
                }
            )

        # 2. Compliance RAG check
        wants_compliance = any(
            kw in q_lower
            for kw in (
                "compliance",
                "customs",
                "regulation",
                "rule",
                "policy",
                "sop",
                "protocol",
                "requirement",
                "require",
                "document",
                "temperature",
                "temp",
                "cold-chain",
                "cold chain",
                "reefer",
                "excursion",
                "quarantine",
                "spoilage",
                "shelf life",
                "compressor",
                "calibration",
                "pti",
                "pre-trip",
                "veterinary",
                "sanitary",
                "health certificate",
                "thermograph",
                "data-logger",
                "pasteur",
                "hold",
                "risk",
                "certificate",
                "filing",
                "human review",
                "escalat",
                "mars",
                "rocket",
                "spacecraft",
            )
        )
        if wants_compliance:
            plan.append({"tool": "compliance_rag_tool", "args": {"query": question}})

        # 3. Weather check
        matched_ports = [p for p in _KNOWN_PORTS if p in q_lower]
        wants_weather = any(
            kw in q_lower
            for kw in (
                "weather",
                "storm",
                "wind",
                "wave",
                "gale",
                "typhoon",
                "fog",
                "forecast",
                "sea condition",
                "risk",
            )
        )
        if wants_weather:
            target_port = matched_ports[0] if matched_ports else (prior_ports[0] if prior_ports else None)
            if target_port:
                plan.append({"tool": "weather_tool", "args": {"location": target_port}})
            elif not shp_matches and (
                "weather" in q_lower or "storm" in q_lower or "forecast" in q_lower
            ):
                plan.append({"tool": "weather_tool", "args": {"location": "Rotterdam"}})

        # 4. Web search check (news, advisories, congestion, strikes, canal disruptions)
        wants_web = any(
            kw in q_lower
            for kw in (
                "news",
                "advisory",
                "advisories",
                "latest",
                "current",
                "congestion",
                "strike",
                "disruption",
                "red sea",
                "suez",
                "panama",
                "canal",
                "tariff",
                "bulletin",
                "web search",
            )
        )
        if wants_web:
            plan.append({"tool": "web_search_tool", "args": {"query": question}})

        # Default fallback for non-greeting domain queries: search compliance docs
        if not plan:
            plan.append({"tool": "compliance_rag_tool", "args": {"query": question}})

        return plan[: self.settings.max_agent_steps]

    def _node_plan_tools(self, state: OrchestratorState) -> dict[str, Any]:
        prior_state = state.get("prior_agent_state") or {}
        known_shipments = list(prior_state.get("last_shipment_ids") or [])
        question = state["sanitized_question"]
        budget = self._get_budget(state)

        candidate_tools, filter_mode = filter_candidate_tools(question, prior_state)
        mode = self.llm_gateway.effective_mode
        plan: list[dict[str, Any]] | None = None

        # Fast-path pure greetings without wasting a tool-planning LLM call
        if filter_mode == "greeting" or is_greeting_or_smalltalk(question):
            plan = []
        elif self.llm_gateway.is_llm_enabled:
            plan = self.llm_gateway.plan_tools_with_llm(
                question=question,
                conversation_summary=state.get("conversation_summary", ""),
                known_shipment_ids=known_shipments,
                allowed_tools=candidate_tools,
                budget=budget,
            )

        # IMPORTANT: Only fall back when `plan is None` (planning error or demo mode).
        # An intentional `plan == []` from the LLM means "zero tools needed — reply directly".
        if plan is None:
            plan = self._deterministic_plan(question, prior_state)
            if self.llm_gateway.is_llm_enabled:
                mode = f"{mode}(router_fallback)"

        max_calls = min(self.settings.max_agent_steps, self.settings.max_tool_calls)
        plan = plan[:max_calls]

        logger.info(
            "Planned %d tool step(s): %s (filter_mode=%s, candidates=%s)",
            len(plan),
            [p["tool"] for p in plan],
            filter_mode,
            candidate_tools,
            extra={"request_id": state["request_id"], "event": "plan_tools"},
        )
        return {
            "planned_tools": plan,
            "filtered_tools": candidate_tools,
            "tool_filter_mode": filter_mode,
            "next_tool_index": 0,
            "step_count": 0,
            "tool_traces": [],
            "tool_errors": [],
            "shipment_results": [],
            "referenced_shipment_ids": [],
            "rag_result": None,
            "weather_results": [],
            "web_results": [],
            "mode": mode,
            "budget_exhausted_reason": None,
        }

    def _invoke_with_timeout(
        self,
        fn,
        *args,
        timeout_seconds: float | None = None,
        **kwargs,
    ):
        eff_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self.settings.tool_timeout_seconds)
        )
        future = self._executor.submit(fn, *args, **kwargs)
        return future.result(timeout=max(0.05, eff_timeout))

    def _node_execute_tool_step(self, state: OrchestratorState) -> dict[str, Any]:
        planned = list(state.get("planned_tools") or [])
        idx = state.get("next_tool_index", 0)
        step_count = state.get("step_count", 0)
        budget = self._get_budget(state)

        can_run, budget_reason = budget.can_run_tool()
        if not can_run:
            logger.warning(
                "Execution budget exhausted before tool step %d: %s",
                idx,
                budget_reason,
                extra={"request_id": state["request_id"], "event": "budget_exhausted"},
            )
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="tool",
                    event_type="budget_exhausted",
                    severity="WARNING",
                    request_id=state["request_id"],
                    tenant_id=state["tenant_id"],
                    user_id=state["user_id"],
                    message=f"Execution budget exhausted ({budget_reason}); stopping further tool calls.",
                    details={"reason": budget_reason, "steps_used": budget.steps_used},
                )
            return {
                "next_tool_index": len(planned),
                "budget_exhausted_reason": budget_reason,
            }

        if idx >= len(planned) or step_count >= self.settings.max_agent_steps:
            return {"next_tool_index": len(planned)}

        spec = planned[idx]
        tool_name = spec["tool"]
        tool_args = dict(spec.get("args") or {})
        t0 = time.perf_counter()
        budget.record_step()
        budget.record_tool_call()

        traces = list(state.get("tool_traces") or [])
        errors = list(state.get("tool_errors") or [])
        shipments = list(state.get("shipment_results") or [])
        ref_ids = list(state.get("referenced_shipment_ids") or [])
        rag_result = state.get("rag_result")
        weather_results = list(state.get("weather_results") or [])
        web_results = list(state.get("web_results") or [])
        breaker = self.circuit_breakers.get(tool_name)
        eff_timeout = min(
            float(self.settings.tool_timeout_seconds),
            max(0.1, budget.remaining_wall_seconds),
        )

        def _run_tool_once():
            if tool_name == "shipment_tool":
                return self._invoke_with_timeout(
                    self.shipment_tool.run,
                    tenant_id=state["tenant_id"],
                    shipment_id=tool_args.get("shipment_id"),
                    status=tool_args.get("status"),
                    port=tool_args.get("port"),
                    product=tool_args.get("product"),
                    cold_chain_alert_only=bool(tool_args.get("cold_chain_alert_only", False)),
                    hazmat_only=bool(tool_args.get("hazmat_only", False)),
                    timeout_seconds=eff_timeout,
                )
            if tool_name == "compliance_rag_tool":
                query = str(tool_args.get("query") or state["sanitized_question"])
                if shipments:
                    s0 = shipments[0]
                    query = (
                        f"{query} {s0.get('product_type', '')} "
                        f"{s0.get('cold_chain_status', '')} "
                        f"{s0.get('hs_code', '')} {s0.get('customs_status', '')}"
                    )
                return self._invoke_with_timeout(
                    self.compliance_tool.run,
                    query=query,
                    timeout_seconds=eff_timeout,
                )
            if tool_name == "weather_tool":
                location = str(tool_args.get("location") or "Rotterdam")
                return self._invoke_with_timeout(
                    self.weather_tool.run,
                    location=location,
                    timeout_seconds=eff_timeout,
                )
            if tool_name == "web_search_tool":
                query = str(tool_args.get("query") or state["sanitized_question"])
                return self._invoke_with_timeout(
                    self.web_search_tool.run,
                    query=query,
                    timeout_seconds=eff_timeout,
                )
            raise ValueError(f"Unknown tool: {tool_name}")

        try:
            with trace_span(f"tool:{tool_name}", run_type="tool", metadata={"args": tool_args}):
                out = execute_with_resilience(
                    _run_tool_once,
                    service_name=tool_name,
                    breaker=breaker,
                    budget=budget,
                    max_retries=self.settings.max_tool_retries,
                    base_delay_seconds=self.settings.retry_base_delay_seconds,
                    max_delay_seconds=self.settings.retry_max_delay_seconds,
                )

                if tool_name == "shipment_tool":
                    shipments.extend(out.get("shipments", []))
                    for sid in out.get("shipment_ids", []):
                        if sid not in ref_ids:
                            ref_ids.append(sid)
                    summary = out.get("message", "")
                    is_mock = bool(out.get("is_mock", False))

                    # Dynamic enrichment when a shipment is discovered
                    q_lower = state["sanitized_question"].lower()
                    if out.get("shipments"):
                        s0 = out["shipments"][0]
                        if any(
                            w in q_lower
                            for w in ("risk", "weather", "storm", "delay", "assess", "overview")
                        ):
                            dest_port = s0["destination_port"]
                            if (
                                not any(p["tool"] == "weather_tool" for p in planned)
                                and len(planned) < self.settings.max_agent_steps
                            ):
                                planned.append({"tool": "weather_tool", "args": {"location": dest_port}})
                        if any(
                            w in q_lower
                            for w in (
                                "compliance",
                                "customs",
                                "requirement",
                                "rule",
                                "document",
                                "hold",
                                "risk",
                                "temperature",
                                "cold-chain",
                                "cold chain",
                                "excursion",
                                "spoilage",
                                "compressor",
                            )
                        ):
                            if (
                                rag_result is None
                                and not any(p["tool"] == "compliance_rag_tool" for p in planned)
                                and len(planned) < self.settings.max_agent_steps
                            ):
                                planned.append(
                                    {
                                        "tool": "compliance_rag_tool",
                                        "args": {
                                            "query": (
                                                f"{state['sanitized_question']} "
                                                f"{s0.get('product_type', '')} "
                                                f"{s0.get('cold_chain_status', '')} "
                                                f"{s0.get('destination_port', '')} "
                                                f"{s0.get('customs_status', '')}"
                                            ).strip()
                                        },
                                    }
                                )
                elif tool_name == "compliance_rag_tool":
                    rag_result = out
                    summary = out.get("message", "")
                    is_mock = False
                elif tool_name == "weather_tool":
                    weather_results.append(out)
                    summary = (
                        f"{out.get('location')}: {out.get('condition')} "
                        f"(risk={out.get('risk_level')}, wind={out.get('wind_knots')} kt)"
                    )
                    is_mock = bool(out.get("is_mock", True))
                elif tool_name == "web_search_tool":
                    web_results.append(out)
                    summary = f"Found {len(out.get('results', []))} maritime advisory result(s)."
                    is_mock = bool(out.get("is_mock", True))
                else:
                    raise ValueError(f"Unknown tool: {tool_name}")

            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            record_tool_call(tool_name, "ok", is_mock, duration_ms)
            trace_obj = ToolCallTrace(
                tool_name=tool_name,
                arguments=tool_args,
                status="ok",
                duration_ms=duration_ms,
                summary=summary,
                is_mock=is_mock,
            ).model_dump()
            traces.append(trace_obj)
            logger.info(
                "Tool %s completed in %.2f ms: %s",
                tool_name,
                duration_ms,
                summary,
                extra={
                    "request_id": state["request_id"],
                    "tool_name": tool_name,
                    "latency_ms": duration_ms,
                    "status": "ok",
                },
            )

        except CircuitOpenError as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            record_tool_call(tool_name, "circuit_open", True, duration_ms)
            record_circuit_breaker_event(tool_name, "short_circuit")
            errors.append(f"{tool_name}:circuit_open")
            traces.append(
                ToolCallTrace(
                    tool_name=tool_name,
                    arguments=tool_args,
                    status="error",
                    duration_ms=duration_ms,
                    summary=str(exc),
                ).model_dump()
            )
            logger.warning(
                "Tool %s short-circuited by open circuit breaker (retry_after=%.1fs)",
                tool_name,
                exc.retry_after_seconds,
                extra={
                    "request_id": state["request_id"],
                    "tool_name": tool_name,
                    "event": "circuit_breaker_short_circuited",
                },
            )
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="tool",
                    event_type="circuit_breaker_short_circuited",
                    severity="WARNING",
                    request_id=state["request_id"],
                    tenant_id=state["tenant_id"],
                    user_id=state["user_id"],
                    message=str(exc),
                    details={
                        "tool_name": tool_name,
                        "retry_after_seconds": round(exc.retry_after_seconds, 2),
                    },
                )

        except FuturesTimeoutError:
            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            record_tool_call(tool_name, "timeout", True, duration_ms)
            errors.append(f"{tool_name}:timeout")
            traces.append(
                ToolCallTrace(
                    tool_name=tool_name,
                    arguments=tool_args,
                    status="timeout",
                    duration_ms=duration_ms,
                    summary=f"Timed out after {self.settings.tool_timeout_seconds}s.",
                ).model_dump()
            )
            logger.error(
                "Tool %s timed out after %.2f ms",
                tool_name,
                duration_ms,
                extra={"request_id": state["request_id"], "tool_name": tool_name, "status": "timeout"},
            )
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="tool",
                    event_type="tool_timeout",
                    severity="ERROR",
                    request_id=state["request_id"],
                    tenant_id=state["tenant_id"],
                    user_id=state["user_id"],
                    message=f"Tool '{tool_name}' timed out after {duration_ms:.2f} ms.",
                    details={
                        "tool_name": tool_name,
                        "latency_ms": duration_ms,
                        "timeout_seconds": self.settings.tool_timeout_seconds,
                    },
                )
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            record_tool_call(tool_name, "error", True, duration_ms)
            errors.append(f"{tool_name}:{type(exc).__name__}")
            traces.append(
                ToolCallTrace(
                    tool_name=tool_name,
                    arguments=tool_args,
                    status="error",
                    duration_ms=duration_ms,
                    summary=f"Tool failed safely ({type(exc).__name__}).",
                ).model_dump()
            )
            logger.error(
                "Tool %s failed (%s)",
                tool_name,
                type(exc).__name__,
                extra={
                    "request_id": state["request_id"],
                    "tool_name": tool_name,
                    "error_type": type(exc).__name__,
                    "status": "error",
                },
            )
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="tool",
                    event_type="tool_error",
                    severity="ERROR",
                    request_id=state["request_id"],
                    tenant_id=state["tenant_id"],
                    user_id=state["user_id"],
                    message=f"Tool '{tool_name}' failed ({type(exc).__name__}).",
                    details={
                        "tool_name": tool_name,
                        "error_type": type(exc).__name__,
                        "latency_ms": duration_ms,
                    },
                )

        return {
            "planned_tools": planned,
            "next_tool_index": idx + 1,
            "step_count": step_count + 1,
            "tool_traces": traces,
            "tool_errors": errors,
            "shipment_results": shipments,
            "referenced_shipment_ids": ref_ids,
            "rag_result": rag_result,
            "weather_results": weather_results,
            "web_results": web_results,
        }

    def _build_tool_context(self, state: OrchestratorState) -> str:
        parts: list[str] = []
        if state.get("shipment_results"):
            parts.append(f"SHIPMENTS:\n{state['shipment_results']}")
        rag = state.get("rag_result")
        if rag is not None:
            parts.append(
                f"COMPLIANCE_RAG (sufficient={rag.get('has_sufficient_evidence')}):\n"
                f"{rag.get('context_text') or 'INSUFFICIENT_EVIDENCE'}"
            )
        if state.get("weather_results"):
            parts.append(f"WEATHER:\n{state['weather_results']}")
        if state.get("web_results"):
            parts.append(f"WEB_ADVISORIES:\n{state['web_results']}")
        return "\n\n".join(parts)

    def _build_structured_demo_answer(self, state: OrchestratorState) -> str:
        """Grounded deterministic synthesis used when no LLM is enabled (or on LLM fallback)."""
        if not (state.get("tool_traces") or []):
            q = (state.get("sanitized_question") or "").strip().lower()
            if any(w in q for w in ("thank", "thx")):
                return "You're welcome! Let me know if you'd like to check any shipments, compliance guidelines, or port conditions."
            if any(w in q for w in ("bye", "goodbye")):
                return "Goodbye! Feel free to return anytime you need help evaluating a shipment or compliance requirement."
            return (
                "Hello! I'm doing well, thank you for asking. "
                "I'm **RouteWise AI**, your maritime dairy cold-chain shipping risk assistant. "
                "I can help you check fictional sea-freight dairy shipments (milk, cheese, "
                "yoghurt, butter), cold-chain SOPs, port weather forecasts, and maritime "
                "reefer advisories. What would you like to look into today?"
            )

        sections: list[str] = []
        shipments = state.get("shipment_results") or []
        rag = state.get("rag_result")
        weathers = state.get("weather_results") or []
        webs = state.get("web_results") or []
        errors = state.get("tool_errors") or []

        if any(t["tool_name"] == "shipment_tool" for t in (state.get("tool_traces") or [])):
            if shipments:
                lines = ["### Maritime Dairy Shipment Records (Fictional Sample Data)"]
                for s in shipments:
                    cur_temp = (
                        f"{s['current_temp_c']:+.1f}C"
                        if s.get("current_temp_c") is not None
                        else "N/A"
                    )
                    lines.append(
                        f"- **{s['shipment_id']}** — **{s.get('product_type') or s['cargo_description']}** "
                        f"({s.get('quantity') or 'Reefer'} | Status: `{s['status']}` | "
                        f"Cold-Chain: `{s.get('cold_chain_status', 'NOMINAL')}` | "
                        f"Temp: `{cur_temp}` vs required `{s.get('required_temp_c', 'N/A')}` | "
                        f"Customs: `{s['customs_status']}`): "
                        f"{s['origin_port']} -> {s['destination_port']} via {s['carrier']} "
                        f"({s['vessel_name']}), ETA `{s['eta_utc']}`, "
                        f"HS `{s['hs_code']}`, Incoterms `{s['incoterms']}`, "
                        f"Value USD {s['cargo_value_usd']:,.0f}. Notes: {s['risk_notes']}"
                    )
                sections.append("\n".join(lines))
            else:
                sections.append(
                    "### Maritime Dairy Shipment Records\n"
                    f"No matching fictional dairy shipment records were found within your workspace (`{state['tenant_id']}`)."
                )

        if rag is not None:
            if rag.get("has_sufficient_evidence"):
                lines = ["### Cold-Chain & Compliance Guidance (Fictional Sample Policies — Not Legal Advice)"]
                for p in rag.get("passages", [])[:3]:
                    snippet = p["text"].replace("\n", " ").strip()
                    snippet = re.sub(
                        r"DISCLAIMER:\s*FICTIONAL[^.]*\.\s*NOT REAL[^.]*\.\s*",
                        "",
                        snippet,
                        flags=re.IGNORECASE,
                    ).strip()
                    if len(snippet) > 700:
                        snippet = snippet[:697].rstrip() + "..."
                    lines.append(
                        f"- {snippet} **[{p['document_name']}, p. {p['page_number']}]**"
                    )
                sections.append("\n".join(lines))
            else:
                sections.append(
                    "### Compliance Guidance\n"
                    "The retrieved sample compliance documents do **not** provide enough "
                    "information to reliably answer this compliance question. Please consult "
                    "an official regulatory source or a licensed trade compliance officer."
                )

        if weathers:
            lines = ["### Port & Corridor Weather (Simulated Feed)"]
            for w in weathers:
                wave_txt = f", waves {w['wave_height_m']}m" if w.get("wave_height_m") is not None else ""
                lines.append(
                    f"- **{w.get('location')}**: {w.get('condition')} — "
                    f"Risk **{w.get('risk_level')}**, wind {w.get('wind_knots')} knots{wave_txt}. "
                    f"{w.get('advisory', '')}"
                )
            sections.append("\n".join(lines))

        if webs:
            lines = ["### Maritime News & Advisories (Simulated Feed)"]
            for w in webs:
                for item in w.get("results", [])[:3]:
                    lines.append(f"- **{item['title']}**: {item['snippet']}")
            sections.append("\n".join(lines))

        if errors:
            sections.append(
                f"### Service Warnings\nSome checks did not complete cleanly: `{', '.join(errors)}`."
            )

        if state.get("budget_exhausted_reason"):
            sections.append(
                "### Execution Budget Notice\n"
                f"Stopped additional tool calls because the request reached `{state['budget_exhausted_reason']}`. "
                "The summary above uses all evidence gathered within the budget."
            )

        return "\n\n".join(sections)

    def _node_synthesize(self, state: OrchestratorState) -> dict[str, Any]:
        rag = state.get("rag_result")
        citations = rag.get("citations", []) if rag else []
        tool_context = self._build_tool_context(state)
        budget = self._get_budget(state)

        llm_answer = None
        if self.llm_gateway.is_llm_enabled and budget.check() is None:
            llm_answer = self.llm_gateway.synthesize_with_llm(
                question=state["sanitized_question"],
                conversation_summary=state.get("conversation_summary", ""),
                tool_context=tool_context,
                budget=budget,
            )

        if llm_answer:
            return {"draft_answer": llm_answer, "citations": citations, "llm_degraded": False}
        draft = self._build_structured_demo_answer(state)
        degraded = self.llm_gateway.is_llm_enabled
        if degraded:
            draft = f"{LLM_UNAVAILABLE_NOTICE}\n\n{draft}"
        return {"draft_answer": draft, "citations": citations, "llm_degraded": degraded}

    def _node_hitl_assess(self, state: OrchestratorState) -> dict[str, Any]:
        # Idempotency guard for durable checkpoint resumption: never create duplicate review items
        if state.get("hitl_recorded"):
            return {}
        reasons = self.hitl_queue.assess_risk_reasons(
            shipments=state.get("shipment_results") or [],
            weather_results=state.get("weather_results") or [],
            rag_result=state.get("rag_result"),
            tool_errors=state.get("tool_errors") or [],
        )
        summary = self.hitl_queue.enqueue_if_needed(
            conversation_id=state["conversation_id"],
            tenant_id=state["tenant_id"],
            user_id=state["user_id"],
            question=state["sanitized_question"],
            draft_answer=state.get("draft_answer", ""),
            reasons=reasons,
            request_id=state.get("request_id"),
        )
        return {"hitl_summary": summary.model_dump(), "hitl_recorded": True}

    def _node_guardrail_out(self, state: OrchestratorState) -> dict[str, Any]:
        """Runs output guardrails on BOTH freshly generated AND cached answers."""
        candidate = state.get("draft_answer") or state.get("final_answer") or ""
        out_check = check_output(candidate, tenant_id=state["tenant_id"])
        if out_check.blocked:
            record_guardrail_block("output")
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="guardrail",
                    event_type="guardrail_output_blocked",
                    severity="WARNING",
                    request_id=state.get("request_id"),
                    tenant_id=state.get("tenant_id"),
                    user_id=state.get("user_id"),
                    message=f"Output blocked by guardrails (flags={out_check.flags}).",
                    details={"flags": list(out_check.flags)},
                    emit_to_stdout=True,
                )
        return {
            "final_answer": out_check.safe_text,
            "output_flags": out_check.flags,
            "pii_redacted": bool(state.get("pii_redacted", False) or out_check.pii_redacted),
        }

    def _node_persist_and_cache(self, state: OrchestratorState) -> dict[str, Any]:
        # Idempotency guard for durable checkpoint resumption: never duplicate persisted turns
        if state.get("persisted"):
            return {}
        conv_id = state["conversation_id"]
        tenant_id = state["tenant_id"]
        user_id = state["user_id"]
        final_answer = state.get("final_answer", "")

        self.conversation_repo.append_message(
            conversation_id=conv_id,
            tenant_id=tenant_id,
            user_id=user_id,
            role="user",
            content=state.get("sanitized_question", state["raw_question"]),
            metadata={"request_id": state["request_id"]},
        )
        self.conversation_repo.append_message(
            conversation_id=conv_id,
            tenant_id=tenant_id,
            user_id=user_id,
            role="assistant",
            content=final_answer,
            metadata={
                "request_id": state["request_id"],
                "mode": state.get("mode", self.llm_gateway.effective_mode),
                "cache_status": state.get("cache_status", "MISS"),
                "cache_similarity": state.get("cache_similarity"),
                "tool_calls": state.get("tool_traces", []),
                "citations": state.get("citations", []),
                "hitl": state.get("hitl_summary", {}),
                "guardrails": {
                    "input_allowed": bool(state.get("input_allowed", True)),
                    "input_flags": list(state.get("input_flags") or []),
                    "output_flags": list(state.get("output_flags") or []),
                    "pii_redacted": bool(state.get("pii_redacted", False)),
                },
            },
        )

        prior_state = state.get("prior_agent_state") or {}
        ref_ids = state.get("referenced_shipment_ids") or prior_state.get("last_shipment_ids") or []
        ports = [
            s["destination_port"]
            for s in (state.get("shipment_results") or [])
            if s.get("destination_port")
        ] or prior_state.get("last_ports") or []

        turn_count = int(prior_state.get("turn_count", 0)) + 1
        prev_summary = state.get("conversation_summary", "")
        turn_snippet = (
            f"Turn {turn_count}: Q='{state.get('sanitized_question', '')[:110]}' "
            f"| Shipments={ref_ids[:3]} | Ports={ports[:3]}"
        )
        new_summary = f"{prev_summary}\n{turn_snippet}".strip()[-1400:]
        self.conversation_repo.update_summary(conv_id, tenant_id, user_id, new_summary)

        self.conversation_repo.save_agent_state(
            conversation_id=conv_id,
            tenant_id=tenant_id,
            user_id=user_id,
            state_payload={
                "turn_count": turn_count,
                "last_shipment_ids": ref_ids[:5],
                "last_ports": ports[:5],
                "last_tools": [t["tool_name"] for t in (state.get("tool_traces") or [])],
            },
        )

        should_cache = (
            state.get("input_allowed", False)
            and state.get("cache_status") == "MISS"
            and bool(state.get("tool_traces"))
            and not (state.get("tool_errors") or [])
            and "cross_tenant_output_blocked" not in (state.get("output_flags") or [])
            # Never cache degraded answers produced while the AI model was failing.
            and not state.get("llm_degraded", False)
        )
        if should_cache:
            traces_list = state.get("tool_traces") or []
            used_tool_names = [str(t.get("tool_name") or "") for t in traces_list]
            effective_ttl = resolve_cache_ttl_seconds(used_tool_names, self.settings)
            if effective_ttl is None:
                logger.info(
                    "Skipping semantic cache write for volatile tools=%s",
                    used_tool_names,
                    extra={"request_id": state["request_id"], "event": "semantic_cache_volatile_bypass"},
                )
                return {"persisted": True}
            cache_shipments: set[str] = {
                str(s).strip().upper()
                for s in (state.get("referenced_shipment_ids") or [])
                if str(s).strip()
            }
            for m in _SHIPMENT_ID_RE.findall(state.get("sanitized_question") or ""):
                cache_shipments.add(m.upper())
            if any(
                t.get("tool_name") == "shipment_tool"
                and not (t.get("arguments") or {}).get("shipment_id")
                for t in traces_list
            ):
                cache_shipments.add(ALL_SHIPMENTS_TAG)

            cache_docs: set[str] = set()
            for cit in state.get("citations") or []:
                doc_name = str(cit.get("document_name") or "").strip()
                if doc_name:
                    cache_docs.add(doc_name)
            rag_obj = state.get("rag_result") or {}
            for p in rag_obj.get("passages") or []:
                doc_name = str(p.get("document_name") or "").strip()
                if doc_name:
                    cache_docs.add(doc_name)
            if any(t.get("tool_name") == "compliance_rag_tool" for t in traces_list) and not cache_docs:
                cache_docs.add(ALL_COMPLIANCE_DOCS_TAG)

            visible_docs = sorted(d for d in cache_docs if d != ALL_COMPLIANCE_DOCS_TAG)
            self.semantic_cache.store(
                tenant_id=tenant_id,
                user_id=user_id,
                question=state["sanitized_question"],
                payload={
                    "answer": final_answer,
                    "citations": state.get("citations", []),
                    "tool_calls": traces_list,
                    "referenced_shipment_ids": state.get("referenced_shipment_ids", []),
                    "referenced_document_ids": visible_docs,
                    "hitl": state.get("hitl_summary", HitlReviewSummary().model_dump()),
                    "mode": state.get("mode", self.llm_gateway.effective_mode),
                },
                shipment_ids=sorted(cache_shipments),
                document_ids=sorted(cache_docs),
                ttl_seconds=effective_ttl,
            )
        return {"persisted": True}

    def _prepare_initial_state(self, request: ChatRequest) -> tuple[OrchestratorState, float]:
        t0 = time.perf_counter()
        request_id = f"req-{uuid.uuid4().hex[:10]}"
        tenant_id = validate_identifier(request.tenant_id, "tenant_id")
        user_id = validate_identifier(request.user_id, "user_id")
        if request.conversation_id:
            validate_identifier(request.conversation_id, "conversation_id")

        conv_id = self.conversation_repo.ensure_conversation(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=request.conversation_id,
            initial_message=request.message,
        )
        conv_detail = self.conversation_repo.get_conversation_detail(tenant_id, user_id, conv_id)
        has_prior_turns = bool(conv_detail and len(conv_detail.get("messages", [])) > 0)
        summary = (conv_detail or {}).get("summary", "")
        prior_state = (conv_detail or {}).get("agent_state") or {}

        checkpoint_thread_id = f"{tenant_id}:{user_id}:{conv_id}:{request_id}"
        self._new_budget(request_id)
        state: OrchestratorState = {
            "request_id": request_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "conversation_id": conv_id,
            "raw_question": request.message,
            "bypass_cache": request.bypass_cache,
            "has_prior_turns": has_prior_turns,
            "conversation_summary": summary,
            "prior_agent_state": prior_state,
            "started_at": t0,
            "hitl_recorded": False,
            "persisted": False,
            "checkpoint_thread_id": checkpoint_thread_id,
        }
        return state, t0

    def _build_chat_response(self, final_state: OrchestratorState, t0: float) -> ChatResponse:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        request_id = final_state["request_id"]
        tenant_id = final_state["tenant_id"]
        user_id = final_state["user_id"]
        conv_id = final_state["conversation_id"]

        logger.info(
            "Completed chat request in %.2f ms (cache=%s, tools=%d)",
            latency_ms,
            final_state.get("cache_status", "MISS"),
            len(final_state.get("tool_traces") or []),
            extra={
                "request_id": request_id,
                "tenant_id": tenant_id,
                "user_id": user_id,
                "conversation_id": conv_id,
                "cache_status": final_state.get("cache_status", "MISS"),
                "latency_ms": latency_ms,
            },
        )
        return ChatResponse(
            request_id=request_id,
            conversation_id=conv_id,
            answer=final_state.get("final_answer", ""),
            mode=final_state.get("mode", self.llm_gateway.effective_mode),
            cache_status=final_state.get("cache_status", "MISS"),
            cache_similarity=final_state.get("cache_similarity"),
            citations=[Citation(**c) for c in (final_state.get("citations") or [])],
            tool_calls=[ToolCallTrace(**t) for t in (final_state.get("tool_traces") or [])],
            referenced_shipment_ids=list(final_state.get("referenced_shipment_ids") or []),
            guardrails=GuardrailReport(
                input_allowed=bool(final_state.get("input_allowed", True)),
                input_flags=list(final_state.get("input_flags") or []),
                output_flags=list(final_state.get("output_flags") or []),
                pii_redacted=bool(final_state.get("pii_redacted", False)),
            ),
            hitl=HitlReviewSummary(**(final_state.get("hitl_summary") or {})),
            clarification=(
                ClarificationPrompt(**final_state["clarification"])
                if final_state.get("clarification")
                else None
            ),
            latency_ms=latency_ms,
        )

    # ------------------------------------------------------------------
    # Asynchronous clarification: pause with independent work, resume later
    # ------------------------------------------------------------------
    def _try_pause_for_clarification(self, state: OrchestratorState) -> OrchestratorState | None:
        """If the request is ambiguous, execute independent tasks, persist pending state, and pause."""
        if self.clarification_repo is None:
            return None

        raw_question = state.get("raw_question") or ""
        if is_greeting_or_smalltalk(raw_question):
            return None

        prior_state = state.get("prior_agent_state") or {}
        prior_ids = list(prior_state.get("last_shipment_ids") or [])
        need = detect_clarification_need(raw_question, prior_shipment_ids=prior_ids)
        if need is None:
            return None

        # Pure side-effect-free input guardrail check: if blocked, let the graph's guardrail_in
        # node handle and log the block exactly once.
        chk = check_input(
            raw_question,
            tenant_id=state["tenant_id"],
            prior_shipment_ids=prior_ids,
            has_prior_turns=bool(state.get("has_prior_turns", False)),
        )
        if not chk.allowed:
            return None
        question = chk.sanitized_text

        tenant_id = state["tenant_id"]
        user_id = state["user_id"]
        conv_id = state["conversation_id"]

        # Independent Task 1: fetch tenant-scoped shipments to build dynamic selection options
        tenant_shipments: list[dict[str, Any]] = []
        try:
            shp_res = self.shipment_tool.run(tenant_id=tenant_id)
            tenant_shipments = list(shp_res.get("shipments") or [])
        except Exception as exc:
            logger.warning("Independent shipment list failed during clarification: %s", type(exc).__name__)

        # Independent Task 2: if compliance/cold-chain was mentioned, retrieve SOPs immediately
        rag_result: dict[str, Any] | None = None
        citations: list[dict[str, Any]] = []
        independent_traces: list[dict[str, Any]] = []
        independent_summary = ""
        if need.run_independent_compliance:
            t_rag = time.perf_counter()
            try:
                rag_query = (
                    f"{question} maritime dairy cold-chain storage temperature compliance SOP"
                )
                rag_result = self.compliance_tool.run(query=rag_query)
                citations = list(rag_result.get("citations") or [])
                independent_traces.append(
                    {
                        "tool_name": "compliance_rag_tool",
                        "arguments": {"query": rag_query},
                        "status": "ok",
                        "duration_ms": round((time.perf_counter() - t_rag) * 1000, 2),
                        "summary": rag_result.get("summary", "Retrieved cold-chain compliance policies."),
                        "is_mock": False,
                    }
                )
                independent_summary = (
                    "Relevant cold-chain compliance policies have already been loaded while "
                    "waiting for your selection."
                )
            except Exception as exc:
                logger.warning("Independent compliance retrieval failed: %s", type(exc).__name__)

        fields = build_clarification_fields(need, tenant_shipments)
        workflow_snapshot = {
            "need_reason": need.reason,
            "wants_weather": need.wants_weather,
            "wants_advisories": need.wants_advisories,
            "independent_rag_completed": rag_result is not None,
            "rag_result": rag_result,
            "citations": citations,
            "tool_traces": independent_traces,
            "tenant_shipments_index": {
                str(s["shipment_id"]): str(s.get("destination_port") or "")
                for s in tenant_shipments
            },
            "conversation_summary": state.get("conversation_summary", ""),
            "prior_agent_state": prior_state,
        }

        stored = self.clarification_repo.create_pending(
            conversation_id=conv_id,
            tenant_id=tenant_id,
            user_id=user_id,
            original_question=question,
            prompt_title=need.title,
            prompt_message=need.message,
            fields=fields,
            independent_summary=independent_summary,
            workflow_state=workflow_snapshot,
        )
        prompt_dict = stored.to_prompt().model_dump(mode="json")

        # Persist conversation turn so history reflects the clarification prompt
        self.conversation_repo.append_message(
            conversation_id=conv_id,
            tenant_id=tenant_id,
            user_id=user_id,
            role="user",
            content=question,
            metadata={"request_id": state["request_id"]},
        )
        self.conversation_repo.append_message(
            conversation_id=conv_id,
            tenant_id=tenant_id,
            user_id=user_id,
            role="assistant",
            content=need.message,
            metadata={
                "request_id": state["request_id"],
                "clarification": prompt_dict,
                "tool_calls": independent_traces,
            },
        )

        paused_state: OrchestratorState = {
            **state,
            "final_answer": need.message,
            "citations": citations,
            "tool_traces": independent_traces,
            "clarification": prompt_dict,
            "mode": self.llm_gateway.effective_mode,
            "persisted": True,
        }
        return paused_state

    def _prepare_resumed_clarification_state(
        self,
        *,
        clarification_id: str,
        tenant_id: str,
        user_id: str,
        resume_req: ClarificationResumeRequest,
    ) -> tuple[OrchestratorState, float, str]:
        if self.clarification_repo is None:
            raise RuntimeError("Clarification repository is not configured.")

        t0 = time.perf_counter()
        stored = self.clarification_repo.get(clarification_id, tenant_id, user_id)
        if stored is None:
            raise KeyError(f"Clarification '{clarification_id}' not found.")
        if stored.status != "PENDING":
            raise ClarificationStateError(
                f"Clarification '{clarification_id}' has already been resolved (status={stored.status})."
            )

        request_id = f"req-{uuid.uuid4().hex[:10]}"
        self._new_budget(request_id)
        wf = stored.workflow_state or {}
        responses = {} if resume_req.skipped else dict(resume_req.responses or {})

        # Validate optional free-text input through input guardrails
        extra_notes = str(responses.get("additional_notes") or "").strip()
        input_allowed = True
        input_flags: list[str] = []
        refusal_message = ""
        if extra_notes:
            chk = check_input(extra_notes, tenant_id=tenant_id, has_prior_turns=True)
            input_allowed = chk.allowed
            input_flags = list(chk.flags)
            refusal_message = chk.refusal_message
            extra_notes = chk.sanitized_text

        selected_shipment = str(responses.get("shipment_id") or "").strip()
        selected_port = str(responses.get("port_name") or "").strip()
        raw_checks = responses.get("include_checks") or []
        include_checks = (
            [str(c).strip().lower() for c in raw_checks]
            if isinstance(raw_checks, list)
            else []
        )

        # Build the enriched question combining original intent + user clarification
        detail_parts: list[str] = []
        if selected_shipment:
            detail_parts.append(f"Shipment: {selected_shipment}")
        if selected_port:
            detail_parts.append(f"Port: {selected_port}")
        if include_checks:
            detail_parts.append(f"Checks: {', '.join(include_checks)}")
        if extra_notes:
            detail_parts.append(f"Notes: {extra_notes}")
        if resume_req.skipped:
            detail_parts.append("Proceed with default scope (skipped optional details).")

        enriched_question = (
            f"{stored.original_question} ({'; '.join(detail_parts)})"
            if detail_parts
            else stored.original_question
        )

        # Construct ONLY dependent tasks; skip independent compliance task if already completed!
        planned_tools: list[dict[str, Any]] = []
        need_reason = str(wf.get("need_reason") or "")
        shp_port_map: dict[str, str] = dict(wf.get("tenant_shipments_index") or {})

        if selected_shipment:
            planned_tools.append(
                {"tool": "shipment_tool", "args": {"shipment_id": selected_shipment}}
            )
            if not selected_port:
                selected_port = shp_port_map.get(selected_shipment, "")
        elif need_reason == "missing_shipment":
            # User skipped shipment selection: check active alerts / delayed shipments
            planned_tools.append(
                {"tool": "shipment_tool", "args": {"cold_chain_alert_only": True}}
            )

        wants_weather = ("weather" in include_checks) or bool(selected_port and need_reason == "missing_port") or (
            resume_req.skipped and bool(wf.get("wants_weather"))
        )
        if wants_weather:
            port_target = selected_port or "Rotterdam"
            planned_tools.append(
                {"tool": "weather_tool", "args": {"location": port_target}}
            )

        wants_advisories = ("advisories" in include_checks) or (
            resume_req.skipped and bool(wf.get("wants_advisories"))
        )
        if wants_advisories:
            adv_query = f"{selected_port or 'maritime'} dairy reefer port congestion advisory"
            planned_tools.append(
                {"tool": "web_search_tool", "args": {"query": adv_query}}
            )

        already_ran_rag = bool(wf.get("independent_rag_completed"))
        wants_compliance = ("compliance" in include_checks) and not already_ran_rag
        if wants_compliance:
            planned_tools.append(
                {"tool": "compliance_rag_tool", "args": {"query": enriched_question}}
            )

        resumed_state: OrchestratorState = {
            "request_id": request_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "conversation_id": stored.conversation_id,
            "raw_question": enriched_question,
            "sanitized_question": enriched_question,
            "bypass_cache": True,
            "has_prior_turns": True,
            "conversation_summary": str(wf.get("conversation_summary") or ""),
            "prior_agent_state": dict(wf.get("prior_agent_state") or {}),
            "input_allowed": input_allowed,
            "input_flags": input_flags,
            "refusal_message": refusal_message,
            "cache_status": "BYPASS_CONTEXTUAL",
            "planned_tools": planned_tools,
            "next_tool_index": 0,
            "step_count": 0,
            "tool_traces": list(wf.get("tool_traces") or []),
            "tool_errors": [],
            "shipment_results": [],
            "referenced_shipment_ids": [selected_shipment] if selected_shipment else [],
            "rag_result": wf.get("rag_result"),
            "citations": list(wf.get("citations") or []),
            "weather_results": [],
            "web_results": [],
            "started_at": t0,
            "hitl_recorded": False,
            "persisted": False,
            "mode": self.llm_gateway.effective_mode,
        }
        resolved_status = "SKIPPED" if resume_req.skipped else "RESUMED"
        self.clarification_repo.mark_resolved(
            clarification_id=clarification_id,
            status=resolved_status,
            user_response={"skipped": resume_req.skipped, "responses": responses},
        )
        return resumed_state, t0, resolved_status

    def resume_clarification(
        self,
        *,
        clarification_id: str,
        tenant_id: str,
        user_id: str,
        resume_req: ClarificationResumeRequest,
    ) -> ChatResponse:
        """Resume a paused clarification workflow (non-streaming JSON)."""
        state, t0, _ = self._prepare_resumed_clarification_state(
            clarification_id=clarification_id,
            tenant_id=tenant_id,
            user_id=user_id,
            resume_req=resume_req,
        )
        request_id = state["request_id"]
        try:
            if not state.get("input_allowed", True):
                state["final_answer"] = state.get("refusal_message") or "Request blocked by guardrails."
                self._node_persist_and_cache(state)
                return self._build_chat_response(state, t0)

            while self._route_after_tool_step(state) == "more_tools":
                upd = self._node_execute_tool_step(state)
                state.update(upd)

            state.update(self._node_synthesize(state))
            state.update(self._node_hitl_assess(state))
            state.update(self._node_guardrail_out(state))
            self._node_persist_and_cache(state)
            return self._build_chat_response(state, t0)
        finally:
            self._active_budgets.pop(request_id, None)

    def resume_clarification_stream(
        self,
        *,
        clarification_id: str,
        tenant_id: str,
        user_id: str,
        resume_req: ClarificationResumeRequest,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Resume a paused clarification workflow with genuine SSE token streaming."""
        state, t0, _ = self._prepare_resumed_clarification_state(
            clarification_id=clarification_id,
            tenant_id=tenant_id,
            user_id=user_id,
            resume_req=resume_req,
        )
        request_id = state["request_id"]
        try:
            if not state.get("input_allowed", True):
                state["final_answer"] = state.get("refusal_message") or "Request blocked by guardrails."
                self._node_persist_and_cache(state)
                resp = self._build_chat_response(state, t0)
                yield ("chunk", {"delta": resp.answer, "stream_source": "guardrail_refusal"})
                yield ("complete", resp.model_dump(mode="json"))
                return

            yield ("status", {"stage": "resuming", "message": "Running dependent tasks..."})
            while self._route_after_tool_step(state) == "more_tools":
                upd = self._node_execute_tool_step(state)
                state.update(upd)

            rag = state.get("rag_result")
            citations = rag.get("citations", []) if rag else list(state.get("citations") or [])
            state["citations"] = citations
            yield (
                "tool_trace",
                {
                    "cache_status": state.get("cache_status", "BYPASS_CONTEXTUAL"),
                    "tool_calls": state.get("tool_traces") or [],
                    "citations": citations,
                },
            )

            tool_context = self._build_tool_context(state)
            accumulated_parts: list[str] = []
            streamed_from_model = False

            if self.llm_gateway.is_llm_enabled:
                try:
                    for token in self.llm_gateway.stream_synthesize_with_llm(
                        question=state["sanitized_question"],
                        conversation_summary=state.get("conversation_summary", ""),
                        tool_context=tool_context,
                    ):
                        streamed_from_model = True
                        accumulated_parts.append(token)
                        safe_piece, _ = redact_pii(token)
                        yield ("chunk", {"delta": safe_piece, "stream_source": "model"})
                except Exception as exc:
                    logger.warning(
                        "Resumed streaming LLM synthesis failed (%s); falling back.",
                        type(exc).__name__,
                    )
                    accumulated_parts = []
                    streamed_from_model = False

            if streamed_from_model and "".join(accumulated_parts).strip():
                state["draft_answer"] = "".join(accumulated_parts).strip()
                state["llm_degraded"] = False
            else:
                fallback_answer = self._build_structured_demo_answer(state)
                if self.llm_gateway.is_llm_enabled:
                    state["llm_degraded"] = True
                    fallback_answer = f"{LLM_UNAVAILABLE_NOTICE}\n\n{fallback_answer}"
                state["draft_answer"] = fallback_answer
                words = fallback_answer.split(" ")
                for i in range(0, len(words), 5):
                    piece = " ".join(words[i : i + 5]) + (" " if i + 5 < len(words) else "")
                    yield ("chunk", {"delta": piece, "stream_source": "demo_incremental"})
                    time.sleep(0.015)

            state.update(self._node_hitl_assess(state))
            state.update(self._node_guardrail_out(state))
            self._node_persist_and_cache(state)
            resp = self._build_chat_response(state, t0)
            yield ("complete", resp.model_dump(mode="json"))
        finally:
            self._active_budgets.pop(request_id, None)

    # ------------------------------------------------------------------
    # Public non-streaming entry point (with single-flight cache protection & durable checkpoints)
    # ------------------------------------------------------------------
    def run(self, request: ChatRequest, *, checkpoint_thread_id: str | None = None) -> ChatResponse:
        initial_state, t0 = self._prepare_initial_state(request)
        if checkpoint_thread_id:
            initial_state["checkpoint_thread_id"] = checkpoint_thread_id
        request_id = initial_state["request_id"]
        tenant_id = initial_state["tenant_id"]
        user_id = initial_state["user_id"]
        conv_id = initial_state["conversation_id"]
        thread_id = initial_state["checkpoint_thread_id"]

        graph_config: dict[str, Any] = {
            "recursion_limit": max(15, self.settings.max_agent_steps * 3 + 5),
            "run_name": "RouteWiseOrchestrator",
            "configurable": {"thread_id": thread_id},
        }

        try:
            with langsmith_run_context(
                project_name=self.settings.langsmith_project,
                tags=["routewise-ai", f"mode:{self.llm_gateway.effective_mode}"],
                metadata={
                    "request_id": request_id,
                    "tenant_id": tenant_id,
                    "conversation_id": conv_id,
                },
            ):
                with trace_span(
                    "routewise_orchestrator",
                    run_type="chain",
                    metadata={
                        "request_id": request_id,
                        "tenant_id": tenant_id,
                        "conversation_id": conv_id,
                    },
                ):
                    # Check if input requires asynchronous clarification before running the full graph
                    paused = self._try_pause_for_clarification(initial_state)
                    if paused is not None:
                        return self._build_chat_response(paused, t0)

                    if request.bypass_cache or initial_state.get("has_prior_turns"):
                        final_state = self._graph.invoke(initial_state, config=graph_config)
                    else:
                        # Single-flight deduplication prevents concurrent identical queries
                        # from the same user/tenant from duplicating LLM & tool execution.
                        with self.semantic_cache.single_flight(
                            tenant_id, user_id, request.message
                        ):
                            final_state = self._graph.invoke(initial_state, config=graph_config)
            return self._build_chat_response(final_state, t0)
        finally:
            self._active_budgets.pop(request_id, None)

    def resume(self, checkpoint_thread_id: str) -> ChatResponse:
        """Resume an interrupted LangGraph workflow from its persisted checkpoint safely."""
        if self.checkpointer is None or self.checkpointer.saver is None:
            raise RuntimeError("Durable checkpointing is disabled; cannot resume workflow.")
        t0 = time.perf_counter()
        graph_config: dict[str, Any] = {
            "recursion_limit": max(15, self.settings.max_agent_steps * 3 + 5),
            "run_name": "RouteWiseOrchestratorResume",
            "configurable": {"thread_id": checkpoint_thread_id},
        }
        snapshot = self._graph.get_state(graph_config)
        if not snapshot or not snapshot.values:
            raise ValueError(f"No saved checkpoint found for thread_id '{checkpoint_thread_id}'.")
        req_id = str(snapshot.values.get("request_id") or f"resume-{uuid.uuid4().hex[:8]}")
        self._new_budget(req_id)
        try:
            final_state = self._graph.invoke(None, config=graph_config)
            return self._build_chat_response(final_state, t0)
        finally:
            self._active_budgets.pop(req_id, None)

    # ------------------------------------------------------------------
    # Public streaming entry point (genuine model token streaming over SSE)
    # ------------------------------------------------------------------
    def run_stream(self, request: ChatRequest) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(event_name, payload)` tuples for SSE streaming.

        Streaming & output guardrails architecture:
        1. Pre-synthesis LangGraph subgraph runs `guardrail_in -> cache_lookup ->
           plan_tools -> execute_tool_step` and emits `status` and `tool_trace`.
        2. When an LLM (e.g., Groq) is enabled, tokens stream genuinely from
           `LLMGateway.stream_synthesize_with_llm()` as they arrive. Each small
           chunk buffer is scrubbed for PII/secrets before yielding `chunk`.
        3. After streaming finishes, full-answer `guardrail_out` (`check_output`),
           `hitl_assess`, and `persist_and_cache` run over the complete response;
           the verified final payload is emitted in `complete` (so cross-chunk
           safety or blocking rules are still enforced authoritatively).
        """
        initial_state, t0 = self._prepare_initial_state(request)
        request_id = initial_state["request_id"]
        tenant_id = initial_state["tenant_id"]
        conv_id = initial_state["conversation_id"]

        yield ("status", {"stage": "planning", "message": "Checking request and gathering data..."})

        with langsmith_run_context(
            project_name=self.settings.langsmith_project,
            tags=["routewise-ai", "streaming", f"mode:{self.llm_gateway.effective_mode}"],
            metadata={
                "request_id": request_id,
                "tenant_id": tenant_id,
                "conversation_id": conv_id,
            },
        ):
            with trace_span(
                "routewise_orchestrator_stream",
                run_type="chain",
                metadata={"request_id": request_id, "tenant_id": tenant_id, "conversation_id": conv_id},
            ):
                # Check if input requires asynchronous clarification before running the prep graph
                paused = self._try_pause_for_clarification(initial_state)
                if paused is not None:
                    resp = self._build_chat_response(paused, t0)
                    yield ("clarification", paused["clarification"] or {})
                    yield ("complete", resp.model_dump(mode="json"))
                    return

                state: OrchestratorState = self._prep_graph.invoke(
                    initial_state,
                    config={
                        "recursion_limit": max(15, self.settings.max_agent_steps * 3 + 5),
                        "run_name": "RouteWiseOrchestratorPrep",
                    },
                )

                # Case 1: Blocked at guardrail_in
                if not state.get("input_allowed", True):
                    self._node_persist_and_cache(state)
                    resp = self._build_chat_response(state, t0)
                    yield ("chunk", {"delta": resp.answer, "stream_source": "guardrail_refusal"})
                    yield ("complete", resp.model_dump(mode="json"))
                    return

                # Case 2: Semantic cache HIT (still runs full guardrail_out!)
                if state.get("cache_status") == "HIT":
                    out_upd = self._node_guardrail_out(state)
                    state.update(out_upd)
                    self._node_persist_and_cache(state)
                    resp = self._build_chat_response(state, t0)
                    yield (
                        "tool_trace",
                        {
                            "cache_status": resp.cache_status,
                            "tool_calls": [t.model_dump() for t in resp.tool_calls],
                            "guardrails": resp.guardrails.model_dump(),
                        },
                    )
                    words = resp.answer.split(" ")
                    for i in range(0, len(words), 6):
                        piece = " ".join(words[i : i + 6]) + (" " if i + 6 < len(words) else "")
                        yield ("chunk", {"delta": piece, "stream_source": "semantic_cache"})
                        time.sleep(0.015)
                    yield ("complete", resp.model_dump(mode="json"))
                    return

                # Case 3: Fresh answer synthesis (true model streaming when LLM enabled)
                rag = state.get("rag_result")
                citations = rag.get("citations", []) if rag else []
                state["citations"] = citations
                yield (
                    "tool_trace",
                    {
                        "cache_status": state.get("cache_status", "MISS"),
                        "tool_calls": state.get("tool_traces") or [],
                        "citations": citations,
                    },
                )

                tool_context = self._build_tool_context(state)
                accumulated_parts: list[str] = []
                streamed_from_model = False

                if self.llm_gateway.is_llm_enabled:
                    try:
                        with trace_span("synthesize_stream", run_type="chain"):
                            for token in self.llm_gateway.stream_synthesize_with_llm(
                                question=state["sanitized_question"],
                                conversation_summary=state.get("conversation_summary", ""),
                                tool_context=tool_context,
                            ):
                                streamed_from_model = True
                                accumulated_parts.append(token)
                                safe_piece, _ = redact_pii(token)
                                yield ("chunk", {"delta": safe_piece, "stream_source": "model"})
                    except Exception as exc:
                        logger.warning(
                            "Streaming LLM synthesis failed (%s); falling back to grounded synthesis.",
                            type(exc).__name__,
                        )
                        if streamed_from_model:
                            # Some tokens were already shown: visibly separate them
                            # from the fallback answer instead of silently mixing.
                            yield ("chunk", {"delta": "\n\n---\n\n", "stream_source": "fallback"})
                        accumulated_parts = []
                        streamed_from_model = False

                if streamed_from_model and "".join(accumulated_parts).strip():
                    state["draft_answer"] = "".join(accumulated_parts).strip()
                    state["llm_degraded"] = False
                else:
                    # Demo mode or fallback: stream deterministically in small readable increments
                    fallback_answer = self._build_structured_demo_answer(state)
                    if self.llm_gateway.is_llm_enabled:
                        state["llm_degraded"] = True
                        fallback_answer = f"{LLM_UNAVAILABLE_NOTICE}\n\n{fallback_answer}"
                    state["draft_answer"] = fallback_answer
                    words = fallback_answer.split(" ")
                    for i in range(0, len(words), 5):
                        piece = " ".join(words[i : i + 5]) + (" " if i + 5 < len(words) else "")
                        yield ("chunk", {"delta": piece, "stream_source": "demo_incremental"})
                        time.sleep(0.018)

                # Full-answer HITL assessment + authoritative full-answer output guardrails + persistence
                hitl_upd = self._node_hitl_assess(state)
                state.update(hitl_upd)
                out_upd = self._node_guardrail_out(state)
                state.update(out_upd)
                self._node_persist_and_cache(state)

                resp = self._build_chat_response(state, t0)
                yield ("complete", resp.model_dump(mode="json"))
