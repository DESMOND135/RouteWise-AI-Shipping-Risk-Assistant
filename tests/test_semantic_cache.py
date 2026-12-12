"""Tests for semantic cache: threshold, TTL, tenant/user isolation, follow-up bypass, and invalidation."""

from __future__ import annotations

import time

from routewise.cache.semantic_cache import SemanticCache, is_context_dependent_followup
from routewise.config import Settings
from routewise.rag.embeddings import HashingEmbedder


def test_semantic_cache_tenant_and_user_isolation():
    settings = Settings(cache_backend="memory", semantic_cache_threshold=0.90, semantic_cache_ttl_seconds=60)
    cache = SemanticCache(embedder=HashingEmbedder(), settings=settings)

    q = "What is the status and risk for shipment SHP-2026-1001?"
    cache.store(
        tenant_id="tenant-acme",
        user_id="alice-ops",
        question=q,
        payload={"answer": "Alice ACME answer"},
        shipment_ids=["SHP-2026-1001"],
    )

    # Same tenant + same user -> HIT
    hit = cache.lookup("tenant-acme", "alice-ops", q)
    assert hit.hit is True
    assert hit.status == "HIT"
    assert hit.payload["answer"] == "Alice ACME answer"

    # Different user in same tenant -> MISS (never share across users)
    miss_user = cache.lookup("tenant-acme", "bob-logistics", q)
    assert miss_user.hit is False
    assert miss_user.status == "MISS"

    # Different tenant -> MISS (never share across tenants)
    miss_tenant = cache.lookup("tenant-globex", "carol-trade", q)
    assert miss_tenant.hit is False


def test_semantic_cache_ttl_expiration():
    settings = Settings(cache_backend="memory", semantic_cache_threshold=0.90, semantic_cache_ttl_seconds=10)
    cache = SemanticCache(embedder=HashingEmbedder(), settings=settings)
    cache.ttl = 0.05  # fast expiry for unit test

    q = "Check port weather in Rotterdam"
    cache.store("tenant-acme", "alice-ops", q, payload={"answer": "Storm warning"})
    time.sleep(0.08)

    res = cache.lookup("tenant-acme", "alice-ops", q)
    assert res.hit is False
    assert res.status == "MISS"


def test_followup_context_bypass():
    assert is_context_dependent_followup("What about its weather?", has_prior_turns=True) is True
    assert is_context_dependent_followup("Any customs hold?", has_prior_turns=True) is True
    assert is_context_dependent_followup("Check shipment SHP-2026-1001 weather", has_prior_turns=True) is False
    assert is_context_dependent_followup("What about its weather?", has_prior_turns=False) is False


def test_shipment_id_cache_invalidation():
    settings = Settings(cache_backend="memory", semantic_cache_threshold=0.90, semantic_cache_ttl_seconds=300)
    cache = SemanticCache(embedder=HashingEmbedder(), settings=settings)

    q = "Summarize SHP-2026-1001 status and customs risk"
    cache.store(
        tenant_id="tenant-acme",
        user_id="alice-ops",
        question=q,
        payload={"answer": "Cached SHP-2026-1001 answer"},
        shipment_ids=["SHP-2026-1001"],
    )
    assert cache.lookup("tenant-acme", "alice-ops", q).hit is True

    removed = cache.invalidate_by_shipment("tenant-acme", "SHP-2026-1001")
    assert removed == 1
    assert cache.lookup("tenant-acme", "alice-ops", q).hit is False
