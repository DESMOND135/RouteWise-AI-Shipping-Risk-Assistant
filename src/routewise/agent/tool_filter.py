"""Dynamic tool filtering to bind only relevant tools to the LangGraph LLM planner.

Design:
- Pure greetings / small talk -> `[]` (no tools bound).
- Clear domain intent -> filtered subset of 1 to 3 relevant tools (always preserving
  multi-tool combinations such as shipment + compliance + weather for risk assessments).
- Uncertain / ambiguous requests -> safely fall back to ALL 4 tools so the LLM planner
  never misses a required capability.
"""

from __future__ import annotations

import re
from typing import Any

ALL_TOOL_NAMES: tuple[str, ...] = (
    "shipment_tool",
    "compliance_rag_tool",
    "weather_tool",
    "web_search_tool",
)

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

_SHIPMENT_HINTS = (
    "shipment", "shipments", "cargo", "vessel", "eta", "status", "hold", "delayed",
    "reefer", "excursion", "compressor", "cold-chain", "cold chain", "milk", "cheese",
    "gouda", "mozzarella", "yoghurt", "yogurt", "butter", "dairy", "my orders", "list all",
)
_COMPLIANCE_HINTS = (
    "compliance", "customs", "regulation", "rule", "policy", "sop", "protocol",
    "requirement", "require", "document", "temperature", "temp", "cold-chain", "cold chain",
    "reefer", "excursion", "quarantine", "spoilage", "shelf life", "compressor", "calibration",
    "pti", "pre-trip", "veterinary", "sanitary", "health certificate", "thermograph",
    "data-logger", "pasteur", "hold", "risk", "certificate", "filing", "human review", "escalat",
)
_WEATHER_HINTS = (
    "weather", "storm", "wind", "wave", "gale", "typhoon", "fog", "forecast",
    "sea condition", "marine", "swell", "risk", "delay", "assess", "overview",
)
_WEB_HINTS = (
    "news", "advisory", "advisories", "latest", "current", "congestion", "strike",
    "disruption", "red sea", "suez", "panama", "canal", "tariff", "bulletin", "web search",
)


def filter_candidate_tools(
    question: str,
    prior_state: dict[str, Any] | None = None,
) -> tuple[list[str], str]:
    """Return `(candidate_tool_names, routing_mode)` for the LLM planner.

    `routing_mode` is one of:
    - `"greeting"`: zero tools needed.
    - `"filtered"`: confident subset of 1..3 tools (supports multi-tool questions).
    - `"all_tools_fallback"`: uncertain or broad query -> safely expose all 4 tools.
    """
    text = (question or "").strip()
    if not text or _GREETING_RE.match(text):
        return [], "greeting"

    q_lower = text.lower()
    prior = prior_state or {}
    prior_shipments = list(prior.get("last_shipment_ids") or [])

    selected: list[str] = []

    has_shp_id = bool(_SHIPMENT_ID_RE.search(text))
    has_followup_pronoun = bool(prior_shipments) and bool(
        re.search(r"\b(it|its|that|this|there)\b", q_lower)
    )
    if has_shp_id or has_followup_pronoun or any(k in q_lower for k in _SHIPMENT_HINTS):
        selected.append("shipment_tool")

    if any(k in q_lower for k in _COMPLIANCE_HINTS):
        selected.append("compliance_rag_tool")

    if any(k in q_lower for k in _WEATHER_HINTS):
        selected.append("weather_tool")

    if any(k in q_lower for k in _WEB_HINTS):
        selected.append("web_search_tool")

    if not selected:
        # Uncertain intent: safely expose all tools so the LLM planner can decide
        return list(ALL_TOOL_NAMES), "all_tools_fallback"

    if len(selected) == len(ALL_TOOL_NAMES):
        return selected, "all_tools_fallback"

    return selected, "filtered"
