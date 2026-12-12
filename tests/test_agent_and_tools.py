"""Tests for single-agent LangGraph orchestrator, step limits, timeouts, HITL, and MCP weather."""

from __future__ import annotations

import time

from routewise.config import Settings
from routewise.schemas import ChatRequest
from routewise.tools.weather_tool import WeatherTool


def test_orchestrator_routes_multi_tool_and_triggers_hitl(container):
    resp = container.orchestrator.run(
        ChatRequest(
            message="Assess cold-chain risk, compliance SOPs, and weather for milk shipment SHP-2026-1001.",
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    tools_called = {t.tool_name for t in resp.tool_calls}
    assert "shipment_tool" in tools_called
    assert "compliance_rag_tool" in tools_called
    assert "weather_tool" in tools_called
    assert "SHP-2026-1001" in resp.referenced_shipment_ids
    assert len(resp.citations) >= 1
    # SHP-2026-1001 is USD 285k milk reefer + TEMP_EXCURSION_WARNING + Rotterdam Winter Gale -> HITL!
    assert resp.hitl.requires_review is True
    assert resp.hitl.review_id is not None


def test_orchestrator_followup_restores_state_and_bypasses_cache(container):
    r1 = container.orchestrator.run(
        ChatRequest(
            message="Check shipment SHP-2026-1002 status.",
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    assert "SHP-2026-1002" in r1.referenced_shipment_ids

    r2 = container.orchestrator.run(
        ChatRequest(
            message="What compliance rules apply to it?",
            conversation_id=r1.conversation_id,
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    assert r2.cache_status == "BYPASS_CONTEXTUAL"
    assert any(t.tool_name == "shipment_tool" for t in r2.tool_calls)
    assert any(t.tool_name == "compliance_rag_tool" for t in r2.tool_calls)


def test_orchestrator_enforces_max_steps_and_handles_tool_timeout(container):
    container.settings.max_agent_steps = 2
    container.settings.tool_timeout_seconds = 0.15

    original_run = container.orchestrator.weather_tool.run

    def slow_weather(location: str):
        time.sleep(0.4)
        return original_run(location)

    container.orchestrator.weather_tool.run = slow_weather
    try:
        resp = container.orchestrator.run(
            ChatRequest(
                message="Check weather at Rotterdam and latest maritime news and compliance for SHP-2026-1001.",
                tenant_id="tenant-acme",
                user_id="alice-ops",
                bypass_cache=True,
            )
        )
        # Never exceeds max_agent_steps
        assert len(resp.tool_calls) <= 2
        assert resp.answer  # Graceful response despite timeout/cap
    finally:
        container.orchestrator.weather_tool.run = original_run


def test_greeting_after_compliance_question_skips_tools_and_hitl(container):
    """A conversational greeting after a compliance question must not call tools or trigger HITL."""
    r1 = container.orchestrator.run(
        ChatRequest(
            message="What storage temperature rules apply to chilled milk and frozen butter?",
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    assert any(t.tool_name == "compliance_rag_tool" for t in r1.tool_calls)
    assert len(r1.citations) >= 1

    r2 = container.orchestrator.run(
        ChatRequest(
            message="hi how are you",
            conversation_id=r1.conversation_id,
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    assert r2.tool_calls == []
    assert r2.citations == []
    assert r2.hitl.requires_review is False
    assert r2.hitl.review_id is None
    assert "router_fallback" not in r2.mode
    assert "hello" in r2.answer.lower() or "routewise" in r2.answer.lower()


def test_mcp_weather_server_end_to_end():
    """Verify real local stdio MCP weather server works end-to-end with zero paid APIs."""
    cfg = Settings(weather_provider="mcp", tool_timeout_seconds=10.0)
    tool = WeatherTool(cfg)
    result = tool.run("Rotterdam")
    assert result["is_mock"] is True
    assert result["risk_level"] == "HIGH"
    assert result.get("transport") == "mcp_stdio"
    assert result["source"] == "MCP_MOCK_WEATHER_SERVER"
