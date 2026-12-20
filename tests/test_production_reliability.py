"""Tests for traffic control, circuit breakers, retries, budgets, tool filtering, pgvector/DB RAG, single-flight, and durable checkpoints."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from routewise.agent.budget import ExecutionBudget
from routewise.agent.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    compute_backoff_delay,
    execute_with_resilience,
)
from routewise.agent.tool_filter import ALL_TOOL_NAMES, filter_candidate_tools
from routewise.api.dependencies import build_container
from routewise.api.traffic import LoadShedError, TrafficController
from routewise.cache.semantic_cache import SemanticCache
from routewise.config import Settings
from routewise.llm.gateway import ProviderRateLimiter, estimate_llm_cost_usd
from routewise.rag.embeddings import HashingEmbedder
from routewise.rag.ingestion import ingest_compliance_documents
from routewise.rag.retriever import ComplianceRetriever
from routewise.rag.vector_store import PostgresHybridVectorStore
from routewise.schemas import ChatRequest
from routewise.storage.database import DatabaseManager
from scripts.verify_backup_restore import run_backup_restore_drill


def test_dynamic_tool_filtering_handles_greetings_single_multi_and_uncertain():
    tools_hi, mode_hi = filter_candidate_tools("Hi, how are you?")
    assert tools_hi == [] and mode_hi == "greeting"

    tools_wx, mode_wx = filter_candidate_tools("What is the storm forecast at Rotterdam?")
    assert mode_wx == "filtered"
    assert "weather_tool" in tools_wx
    assert "web_search_tool" not in tools_wx

    tools_multi, mode_multi = filter_candidate_tools(
        "Assess cold-chain risk and weather for shipment SHP-2026-1001"
    )
    assert mode_multi == "filtered"
    assert {"shipment_tool", "compliance_rag_tool", "weather_tool"}.issubset(set(tools_multi))

    tools_uncertain, mode_uncertain = filter_candidate_tools("Can you help me review an unusual situation?")
    assert mode_uncertain == "all_tools_fallback"
    assert set(tools_uncertain) == set(ALL_TOOL_NAMES)


def test_circuit_breaker_lifecycle_and_jittered_backoff_recovery():
    now = [100.0]
    cb = CircuitBreaker(
        service_name="weather_tool",
        failure_threshold=2,
        cooldown_seconds=10.0,
        clock=lambda: now[0],
    )

    calls = [0]

    def _always_fail():
        calls[0] += 1
        raise TimeoutError("upstream timeout")

    # 1st call fails + 1 retry fails -> reaches threshold=2 and OPENS circuit immediately
    with pytest.raises(TimeoutError):
        execute_with_resilience(
            _always_fail,
            service_name="weather_tool",
            breaker=cb,
            max_retries=3,
            base_delay_seconds=0.01,
            max_delay_seconds=0.02,
            sleep_fn=lambda _s: None,
        )
    assert calls[0] == 2
    assert cb.snapshot().state == "OPEN"

    # 2nd call during cooldown short-circuits immediately without invoking fn
    with pytest.raises(CircuitOpenError):
        execute_with_resilience(
            _always_fail,
            service_name="weather_tool",
            breaker=cb,
            max_retries=2,
            sleep_fn=lambda _s: None,
        )
    assert calls[0] == 2

    # Advance clock past cooldown -> HALF_OPEN probe succeeds -> CLOSED
    now[0] += 11.0
    result = execute_with_resilience(
        lambda: "recovered",
        service_name="weather_tool",
        breaker=cb,
        max_retries=1,
        sleep_fn=lambda _s: None,
    )
    assert result == "recovered"
    assert cb.snapshot().state == "CLOSED"

    # Backoff stays bounded within [0, min(max_delay, base * 2^attempt)]
    for attempt in range(4):
        d = compute_backoff_delay(attempt, base_delay_seconds=0.1, max_delay_seconds=0.35)
        assert 0.0 <= d <= min(0.35, 0.1 * (2**attempt))


def test_execution_budget_enforces_steps_tokens_and_cost():
    b = ExecutionBudget(
        max_agent_steps=2,
        max_tool_calls=2,
        max_tokens=500,
        max_cost_usd=0.01,
    )
    assert b.can_run_tool() == (True, None)
    b.record_llm_usage(total_tokens=600, estimated_cost_usd=0.002)
    allowed, reason = b.can_run_tool()
    assert allowed is False and "token_limit" in (reason or "")

    b2 = ExecutionBudget(max_cost_usd=0.005)
    b2.record_llm_usage(total_tokens=100, estimated_cost_usd=0.006)
    allowed2, reason2 = b2.can_run_tool()
    assert allowed2 is False and "cost_limit" in (reason2 or "")


def test_llm_rate_limiter_and_cost_estimation():
    limiter = ProviderRateLimiter(rpm_limit=2, tpm_limit=100)
    assert limiter.acquire(max_wait_seconds=0.0) is True
    assert limiter.acquire(max_wait_seconds=0.0) is True
    assert limiter.acquire(max_wait_seconds=0.05) is False

    cost = estimate_llm_cost_usd("openai/gpt-oss-120b", 1000, 500)
    assert cost is not None and cost > 0
    assert estimate_llm_cost_usd("unknown-custom-model", 1000, 500) is None


@pytest.mark.asyncio
async def test_traffic_controller_bounded_queue_backpressure_and_load_shedding():
    cfg = Settings(
        _env_file=None,
        traffic_control_enabled=True,
        traffic_max_concurrent_requests=1,
        traffic_max_queue_size=1,
        traffic_max_queue_wait_seconds=0.15,
    )
    tc = TrafficController(cfg)

    gate = asyncio.Event()

    async def _hold_slot():
        async with tc.admit("/api/v1/chat"):
            await gate.wait()

    holder = asyncio.create_task(_hold_slot())
    await asyncio.sleep(0.03)

    # 1st waiter occupies the single queue slot and times out with queue_timeout
    waiter1 = asyncio.create_task(_hold_slot())
    await asyncio.sleep(0.03)

    # 2nd waiter exceeds max_queue_size=1 and is shed immediately with queue_full
    with pytest.raises(LoadShedError) as exc_full:
        async with tc.admit("/api/v1/chat"):
            pass
    assert exc_full.value.reason == "queue_full"

    with pytest.raises(LoadShedError) as exc_timeout:
        await waiter1
    assert exc_timeout.value.reason == "queue_timeout"

    gate.set()
    await holder
    assert tc.snapshot().shed_total == 2


def test_database_hybrid_vector_store_and_metadata_filtering(test_settings: Settings, tmp_path: Path):
    cfg = test_settings.model_copy(
        update={
            "storage_backend": "sqlite",
            "sqlite_db_path": str(tmp_path / "rag_db.db"),
            "vector_store_backend": "database",
        }
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    embedder = HashingEmbedder()
    store = PostgresHybridVectorStore(db=db)
    summary = ingest_compliance_documents(cfg.compliance_docs_dir, embedder, store, cfg, db=db)
    assert summary.chunks_indexed > 0
    assert store.count() == summary.chunks_indexed

    # Direct store hybrid search with metadata filter
    q_text = "What is the required storage temperature band for pasteurized milk?"
    raw_hits = store.hybrid_search(
        query_text=q_text,
        query_vector=embedder.embed_query(q_text),
        top_k=5,
        metadata_filter={"document_name": "Cold_Chain_SOP", "page_number": 1},
    )
    assert raw_hits
    for h in raw_hits:
        assert "cold_chain_sop" in h.chunk.document_name.lower()
        assert h.chunk.page_number == 1

    # Full ComplianceRetriever with document_name metadata filter
    retriever = ComplianceRetriever(embedder=embedder, store=store, settings=cfg)
    filtered = retriever.retrieve(
        q_text,
        metadata_filter={"document_name": "Cold_Chain_SOP"},
    )
    assert filtered.hits
    for h in filtered.hits:
        assert "cold_chain_sop" in h.chunk.document_name.lower()


def test_semantic_cache_single_flight_deduplicates_concurrent_queries(tmp_path: Path):
    cfg = Settings(
        _env_file=None,
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "sf_cache.db"),
        cache_backend="database",
        semantic_cache_singleflight_timeout_seconds=3.0,
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    cache = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db)
    q = "Check butter shipment SHP-2026-1004 cold chain status"

    compute_calls = [0]
    barrier = threading.Barrier(2)

    def _worker() -> str:
        barrier.wait()
        with cache.single_flight("tenant-acme", "user1", q) as is_leader:
            if not is_leader:
                hit = cache.lookup("tenant-acme", "user1", q)
                assert hit.hit is True
                return "follower_hit"
            compute_calls[0] += 1
            time.sleep(0.12)
            cache.store("tenant-acme", "user1", q, {"answer": "Leader computed answer"})
            return "leader_computed"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = sorted(f.result() for f in [pool.submit(_worker), pool.submit(_worker)])

    assert results == ["follower_hit", "leader_computed"]
    assert compute_calls[0] == 1
    assert cache.singleflight_coalesced_count == 1


def test_durable_langgraph_checkpoint_resumption_is_idempotent(test_settings: Settings, tmp_path: Path):
    cfg = test_settings.model_copy(
        update={
            "storage_backend": "sqlite",
            "sqlite_db_path": str(tmp_path / "durable_cp.db"),
            "vector_store_backend": "database",
            "cache_backend": "database",
            "durable_checkpoints_enabled": True,
            "local_auth_required": False,
        }
    )
    container = build_container(settings=cfg, auto_bootstrap=True)
    try:
        assert container.checkpointer.backend_name == "sqlite_saver"
        orch = container.orchestrator
        thread_id = "tenant-acme:user1:conv-durable-1:req-durable-1"

        # Simulate a crash right inside `_node_synthesize` on the 1st run (after tools finished!)
        orig_synth = orch._node_synthesize
        fail_once = [True]

        def _flaky_synth(state):
            if fail_once[0]:
                fail_once[0] = False
                raise RuntimeError("Simulated mid-workflow worker crash")
            return orig_synth(state)

        orch._node_synthesize = _flaky_synth  # type: ignore[method-assign]
        orch._graph = orch._build_graph()

        with pytest.raises(RuntimeError, match="Simulated mid-workflow"):
            orch.run(
                ChatRequest(
                    message="What is the status of shipment SHP-2026-1004?",
                    tenant_id="tenant-acme",
                    user_id="user1",
                    bypass_cache=True,
                ),
                checkpoint_thread_id=thread_id,
            )

        # Resume from the persisted SQLite checkpoint: finishes cleanly without repeating completed tools
        resumed = orch.resume(thread_id)
        assert "SHP-2026-1004" in resumed.answer

        # Calling resume again on the completed thread does NOT duplicate persisted messages
        resumed_again = orch.resume(thread_id)
        assert resumed_again.conversation_id == resumed.conversation_id
        detail = container.conversation_repo.get_conversation_detail(
            "tenant-acme", "user1", resumed.conversation_id
        )
        assert detail is not None
        assert len(detail["messages"]) == 2  # Exactly 1 user + 1 assistant message
    finally:
        container.checkpointer.close()
        container.event_logger.stop()


def test_local_backup_and_restore_drill_passes():
    counts = run_backup_restore_drill()
    assert counts["shipments"] >= 7
    assert counts["conversations"] == 1
    assert counts["compliance_chunks"] > 0
    assert counts["semantic_cache"] == 1
