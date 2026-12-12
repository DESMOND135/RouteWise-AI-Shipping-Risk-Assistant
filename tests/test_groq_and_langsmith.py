"""Unit and integration tests for optional Groq integration and LangSmith PII-scrubbed tracing.

Note: These tests use stubbed/mocked LangChain responses to verify configuration,
OpenAI-compatible Groq base URL wiring, native `bind_tools` tool-call parsing,
graceful fallback on missing keys or simulated 429 errors, and LangSmith PII/secret
anonymization. They do NOT make live network calls to Groq or LangSmith servers.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from routewise.api.dependencies import build_container
from routewise.config import Settings
from routewise.llm.gateway import LLMGateway
from routewise.observability.logging_config import scrub_text
from routewise.observability.tracing import (
    build_langsmith_anonymizer,
    configure_langsmith,
    get_langsmith_client,
)
from routewise.schemas import ChatRequest
from routewise.security.guardrails import redact_pii


def test_groq_missing_or_placeholder_key_falls_back_safely_to_demo():
    for bad_key in ("", "your_optional_groq_api_key_here", "change_me"):
        settings = Settings(llm_provider="groq", groq_api_key=bad_key)
        gw = LLMGateway(settings)
        assert gw.is_llm_enabled is False
        assert gw.effective_mode == "demo(groq_unconfigured)"
        ok, msg = gw.health_check()
        assert ok is True
        assert "Fallback to demo" in msg


def test_groq_configuration_uses_env_model_and_openai_compatible_base_url():
    settings = Settings(
        llm_provider="groq",
        groq_api_key="gsk_test_dummy_key_for_unit_test_only",
        groq_model="qwen/qwen3.8-27b",
        groq_base_url="https://api.groq.com/openai/v1",
    )
    gw = LLMGateway(settings)
    assert gw.is_llm_enabled is True
    assert gw.effective_mode == "groq:qwen/qwen3.8-27b"
    assert gw.model_name == "qwen/qwen3.8-27b"
    assert gw.base_url == "https://api.groq.com/openai/v1"
    assert gw._chat_model is not None


def test_groq_native_tool_calling_plan_and_synthesis_with_stubbed_model(tmp_path: Path):
    """Verify native `bind_tools` tool-call parsing + synthesis inside the LangGraph orchestrator."""
    settings = Settings(
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "groq_test.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "groq_vec.json"),
        cache_backend="memory",
        llm_provider="groq",
        groq_api_key="gsk_test_dummy_key_for_unit_test_only",
        groq_model="openai/gpt-oss-20b",
        groq_enable_native_tool_calling=True,
        langsmith_tracing=False,
    )
    container = build_container(settings=settings, auto_bootstrap=True)

    # Stub ChatOpenAI.bind_tools().invoke() and ChatOpenAI.invoke() (no real HTTP call)
    fake_bound = MagicMock()
    fake_bound.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {"name": "shipment_tool", "args": {"shipment_id": "SHP-2026-1001"}, "id": "call_1"},
            {"name": "weather_tool", "args": {"location": "Rotterdam"}, "id": "call_2"},
        ],
    )
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_bound
    fake_model.invoke.return_value = AIMessage(
        content="Stubbed Groq synthesis: SHP-2026-1001 faces a Winter Gale Warning at Rotterdam [MOCK DATA]."
    )
    container.llm_gateway._chat_model = fake_model

    resp = container.orchestrator.run(
        ChatRequest(
            message="Check shipment SHP-2026-1001 and Rotterdam weather.",
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    called_tools = [t.tool_name for t in resp.tool_calls]
    assert "shipment_tool" in called_tools
    assert "weather_tool" in called_tools
    assert "Stubbed Groq synthesis" in resp.answer
    assert resp.mode == "groq:openai/gpt-oss-20b"
    fake_model.bind_tools.assert_called_once()


def test_groq_rate_limit_429_falls_back_gracefully_without_crashing(tmp_path: Path):
    """If Groq returns HTTP 429 or network error, orchestrator falls back to grounded demo mode."""
    settings = Settings(
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "groq_429.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "groq_429_vec.json"),
        cache_backend="memory",
        llm_provider="groq",
        groq_api_key="gsk_test_dummy_key_for_unit_test_only",
        groq_model="openai/gpt-oss-20b",
        langsmith_tracing=False,
    )
    container = build_container(settings=settings, auto_bootstrap=True)

    fake_model = MagicMock()
    fake_model.bind_tools.side_effect = RuntimeError("Error code: 429 - rate_limit_exceeded")
    fake_model.invoke.side_effect = RuntimeError("Error code: 429 - rate_limit_exceeded")
    container.llm_gateway._chat_model = fake_model

    resp = container.orchestrator.run(
        ChatRequest(
            message="What is the status of shipment SHP-2026-1001?",
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    assert "SHP-2026-1001" in resp.referenced_shipment_ids
    assert "router_fallback" in resp.mode
    assert "gsk_test_dummy_key" not in resp.answer


def test_groq_greeting_with_empty_tool_calls_avoids_router_fallback_and_hitl(tmp_path: Path):
    """When Groq returns tool_calls=[] for a greeting, it must NOT trigger router_fallback or HITL."""
    settings = Settings(
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "groq_greet.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "groq_greet_vec.json"),
        cache_backend="memory",
        llm_provider="groq",
        groq_api_key="gsk_test_dummy_key_for_unit_test_only",
        groq_model="openai/gpt-oss-120b",
        groq_enable_native_tool_calling=True,
        langsmith_tracing=False,
    )
    container = build_container(settings=settings, auto_bootstrap=True)

    fake_bound = MagicMock()
    fake_bound.invoke.return_value = AIMessage(content="Hello! How can I help?", tool_calls=[])
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_bound
    fake_model.invoke.return_value = AIMessage(
        content="Hello! I'm doing well. How can I help with your shipments or compliance questions?"
    )
    container.llm_gateway._chat_model = fake_model

    # First ask a genuine compliance question, then send a greeting in the same conversation
    r1 = container.orchestrator.run(
        ChatRequest(
            message="hi how are you",
            tenant_id="tenant-acme",
            user_id="alice-ops",
        )
    )
    assert r1.tool_calls == []
    assert r1.hitl.requires_review is False
    assert "router_fallback" not in r1.mode
    assert "Hello!" in r1.answer


def test_groq_true_token_streaming_emits_model_chunks_and_scrubs_pii(tmp_path: Path):
    """Verify run_stream streams tokens directly from ChatOpenAI.stream() and scrubs PII."""
    from langchain_core.messages import AIMessageChunk

    settings = Settings(
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "groq_stream.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "groq_stream_vec.json"),
        cache_backend="memory",
        llm_provider="groq",
        groq_api_key="gsk_test_dummy_key_for_unit_test_only",
        groq_model="openai/gpt-oss-120b",
        langsmith_tracing=False,
    )
    container = build_container(settings=settings, auto_bootstrap=True)

    fake_bound = MagicMock()
    fake_bound.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{"name": "shipment_tool", "args": {"shipment_id": "SHP-2026-1001"}, "id": "c1"}],
    )
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_bound
    fake_model.stream.return_value = iter(
        [
            AIMessageChunk(content="Shipment SHP-2026-1001 "),
            AIMessageChunk(content="is in transit. Contact "),
            AIMessageChunk(content="leak@example.com for details."),
        ]
    )
    container.llm_gateway._chat_model = fake_model

    events = list(
        container.orchestrator.run_stream(
            ChatRequest(
                message="What is the status of shipment SHP-2026-1001?",
                tenant_id="tenant-acme",
                user_id="alice-ops",
            )
        )
    )
    chunk_events = [d for ev, d in events if ev == "chunk"]
    complete_events = [d for ev, d in events if ev == "complete"]
    assert len(chunk_events) == 3
    assert all(c["stream_source"] == "model" for c in chunk_events)
    assert all("leak@example.com" not in c["delta"] for c in chunk_events)
    assert len(complete_events) == 1
    assert "leak@example.com" not in complete_events[0]["answer"]
    assert "[REDACTED_EMAIL]" in complete_events[0]["answer"]


def test_groq_key_and_pii_redacted_in_logs_guardrails_and_langsmith_anonymizer():
    sample = "Key gsk_abcdefghijklmnopqrstuvwxyz and email ops@example.com and SSN 123-45-6789"

    # Logging scrubber
    scrubbed = scrub_text(sample)
    assert "gsk_abcdefghijklmnopqrstuvwxyz" not in scrubbed
    assert "ops@example.com" not in scrubbed
    assert "123-45-6789" not in scrubbed

    # Guardrail PII redaction
    redacted, flags = redact_pii(sample)
    assert "gsk_abcdefghijklmnopqrstuvwxyz" not in redacted
    assert "pii_redacted:api_secret" in flags

    # LangSmith recursive anonymizer
    anonymizer = build_langsmith_anonymizer()
    payload = {"question": sample, "nested": {"secret": "gsk_abcdefghijklmnopqrstuvwxyz"}}
    masked = anonymizer(payload)
    assert "gsk_abcdefghijklmnopqrstuvwxyz" not in masked["question"]
    assert "ops@example.com" not in masked["question"]
    assert "gsk_abcdefghijklmnopqrstuvwxyz" not in masked["nested"]["secret"]


def test_langsmith_optional_disable_and_placeholder_handling():
    # Disabled by default
    s_off = Settings(langsmith_tracing=False, langsmith_api_key="")
    assert configure_langsmith(s_off) is False
    assert os.environ.get("LANGSMITH_TRACING") == "false"
    assert get_langsmith_client() is None

    # Placeholder key keeps tracing safely disabled
    s_placeholder = Settings(
        langsmith_tracing=True,
        langsmith_api_key="your_optional_langsmith_api_key_here",
    )
    assert configure_langsmith(s_placeholder) is False
    assert os.environ.get("LANGSMITH_TRACING") == "false"

    # Valid-looking dummy key initializes PII-scrubbing client (does not make network calls on init)
    s_on = Settings(
        langsmith_tracing=True,
        langsmith_api_key="lsv2_pt_dummy_unit_test_key_123456",
        langsmith_project="routewise-test-project",
        langsmith_scrub_pii=True,
    )
    try:
        assert configure_langsmith(s_on) is True
        assert get_langsmith_client() is not None
        assert os.environ.get("LANGSMITH_PROJECT") == "routewise-test-project"
    finally:
        # Always reset env so subsequent tests stay offline
        configure_langsmith(s_off)
