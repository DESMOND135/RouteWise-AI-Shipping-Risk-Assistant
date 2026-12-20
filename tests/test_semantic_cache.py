"""Tests for semantic cache: database persistence, 90-day TTL & cleanup, DB triggers, doc changes, and isolation."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from routewise.api.dependencies import build_container
from routewise.cache.semantic_cache import (
    ALL_SHIPMENTS_TAG,
    SemanticCache,
    is_context_dependent_followup,
    resolve_cache_ttl_seconds,
)
from routewise.config import PROJECT_ROOT, Settings
from routewise.rag.embeddings import HashingEmbedder
from routewise.rag.ingestion import ingest_compliance_documents
from routewise.rag.vector_store import LocalHybridVectorStore
from routewise.schemas import ChatRequest
from routewise.storage.conversation_repo import ConversationRepository
from routewise.storage.database import DatabaseManager
from routewise.storage.shipment_repo import ShipmentRepository


def test_default_semantic_cache_uses_database_and_90_day_ttl():
    cfg = Settings(_env_file=None)
    assert cfg.cache_backend == "database"
    assert cfg.semantic_cache_ttl_seconds == 90 * 86400  # 7,776,000 seconds (90 days)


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


def test_database_cache_creation_reuse_persistence_after_restart_and_user_isolation(tmp_path: Path):
    db_file = tmp_path / "persistent_cache.db"
    cfg = Settings(
        _env_file=None,
        storage_backend="sqlite",
        sqlite_db_path=str(db_file),
        cache_backend="database",
        semantic_cache_threshold=0.90,
        semantic_cache_ttl_seconds=90 * 86400,
    )
    db1 = DatabaseManager(cfg)
    db1.init_schema()
    cache1 = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db1)

    question = "What is the cold-chain temperature status of shipment SHP-2026-1004?"
    key = cache1.store(
        tenant_id="tenant-acme",
        user_id="user1",
        question=question,
        payload={"answer": "SHP-2026-1004 butter reefer is NOMINAL at -18.2C."},
        shipment_ids=["SHP-2026-1004"],
        document_ids=["dairy_cold_chain_reefer_sop.pdf"],
    )
    assert key is not None

    # Verify stored table columns directly
    with db1.write_connection() as conn:
        row = db1.execute_fetchone(
            conn,
            "SELECT * FROM semantic_cache WHERE cache_key = %s",
            (key,),
        )
    assert row is not None
    assert row["tenant_id"] == "tenant-acme"
    assert row["user_id"] == "user1"
    assert row["question"] == question
    assert "NOMINAL" in row["answer"]
    assert row["embedding_dim"] == 384
    assert len(json.loads(row["embedding_json"])) == 384
    assert json.loads(row["shipment_ids"]) == ["SHP-2026-1004"]
    assert json.loads(row["document_ids"]) == ["dairy_cold_chain_reefer_sop.pdf"]
    assert row["created_at"] < row["expires_at"]

    # Simulate service restart: brand-new DatabaseManager and SemanticCache instance on same DB
    db2 = DatabaseManager(cfg)
    db2.init_schema()
    cache2 = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db2)

    hit_u1 = cache2.lookup("tenant-acme", "user1", question)
    assert hit_u1.hit is True
    assert hit_u1.status == "HIT"
    assert "NOMINAL" in hit_u1.payload["answer"]

    # Strict user & tenant isolation across restart
    assert cache2.lookup("tenant-acme", "user2", question).hit is False
    assert cache2.lookup("tenant-globex", "user1", question).hit is False


def test_database_cache_expiry_and_cleanup_preserves_shipments_and_conversations(tmp_path: Path):
    cfg = Settings(
        _env_file=None,
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "ttl_cleanup.db"),
        cache_backend="database",
        semantic_cache_threshold=0.90,
        semantic_cache_ttl_seconds=90 * 86400,
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    shp_repo = ShipmentRepository(db)
    shp_repo.seed_from_json(cfg.sample_shipments_path)
    conv_repo = ConversationRepository(db)
    conv_id = conv_repo.ensure_conversation("tenant-acme", "user1", None, "Saved conversation")
    conv_repo.append_message(conv_id, "tenant-acme", "user1", "user", "Saved message")

    cache = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db)

    # Store one long-lived (90-day) entry and one short-lived (0.05s) entry
    q_active = "Active 90-day cached question for SHP-2026-1004"
    cache.store("tenant-acme", "user1", q_active, {"answer": "Still valid"})

    cache.ttl = 0.05
    q_expiring = "Short-lived cached question for Rotterdam weather"
    cache.store("tenant-acme", "user1", q_expiring, {"answer": "Soon expired"})
    time.sleep(0.09)

    # Expired entry must NEVER be returned even before explicit cleanup runs
    cache._last_cleanup_monotonic = time.monotonic()  # defer auto-cleanup during lookup
    expired_lookup = cache.lookup("tenant-acme", "user1", q_expiring)
    assert expired_lookup.hit is False
    assert expired_lookup.status == "MISS"

    # Explicit cleanup deletes ONLY the expired cache row; preserves active cache, shipments & conversations
    removed = cache.cleanup_expired()
    assert removed == 1
    assert cache.lookup("tenant-acme", "user1", q_active).hit is True
    assert len(shp_repo.list_for_tenant("tenant-acme")) > 0
    detail = conv_repo.get_conversation_detail("tenant-acme", "user1", conv_id)
    assert detail is not None and len(detail["messages"]) == 1


def test_database_trigger_auto_invalidates_on_app_and_direct_sql_shipment_updates(tmp_path: Path):
    cfg = Settings(
        _env_file=None,
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "trigger_inv.db"),
        cache_backend="database",
        semantic_cache_threshold=0.90,
        semantic_cache_ttl_seconds=90 * 86400,
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    shp_repo = ShipmentRepository(db)
    shp_repo.seed_from_json(cfg.sample_shipments_path)
    cache = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db)

    q_1001 = "Check cold-chain status of SHP-2026-1001"
    q_1004 = "Check cold-chain status of SHP-2026-1004"
    q_list = "List all delayed dairy shipments"

    cache.store("tenant-acme", "user1", q_1001, {"answer": "1001 cached"}, shipment_ids=["SHP-2026-1001"])
    cache.store("tenant-acme", "user1", q_1004, {"answer": "1004 cached"}, shipment_ids=["SHP-2026-1004"])
    cache.store(
        "tenant-acme",
        "user1",
        q_list,
        {"answer": "Tenant shipment list cached"},
        shipment_ids=["SHP-2026-1002", ALL_SHIPMENTS_TAG],
    )

    # 1. Re-seeding identical JSON (no changed business columns) preserves cached entries
    shp_repo.seed_from_json(cfg.sample_shipments_path)
    assert cache.lookup("tenant-acme", "user1", q_1001).hit is True
    assert cache.lookup("tenant-acme", "user1", q_1004).hit is True
    assert cache.lookup("tenant-acme", "user1", q_list).hit is True

    # 2. Supported application update path on SHP-2026-1001 invalidates 1001 + list, preserves 1004
    updated = shp_repo.update_shipment_fields(
        "tenant-acme",
        "SHP-2026-1001",
        status="CLEARED",
        customs_status="CLEARED",
    )
    assert updated is True
    assert cache.lookup("tenant-acme", "user1", q_1001).hit is False
    assert cache.lookup("tenant-acme", "user1", q_list).hit is False
    assert cache.lookup("tenant-acme", "user1", q_1004).hit is True

    # 3. Direct SQL UPDATE on shipments (simulating direct edit in Neon SQL Editor) fires DB trigger
    with db.write_connection() as conn:
        db.execute_write(
            conn,
            "UPDATE shipments SET current_temp_c = -12.4, cold_chain_status = 'TEMP_EXCURSION_MINOR' "
            "WHERE shipment_id = %s",
            ("SHP-2026-1004",),
        )
        conn.commit()
    assert cache.lookup("tenant-acme", "user1", q_1004).hit is False


def test_compliance_document_change_auto_invalidates_affected_cached_answers(tmp_path: Path):
    docs_dir = tmp_path / "compliance_docs"
    docs_dir.mkdir()
    for src_pdf in sorted((PROJECT_ROOT / "data" / "compliance_docs").glob("*.pdf"))[:2]:
        shutil.copy2(src_pdf, docs_dir / src_pdf.name)
    doc_names = sorted(p.name for p in docs_dir.glob("*.pdf"))
    doc_a, doc_b = doc_names[0], doc_names[1]

    cfg = Settings(
        _env_file=None,
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "doc_inv.db"),
        local_vector_index_path=str(tmp_path / "vec.json"),
        cache_backend="database",
        semantic_cache_threshold=0.90,
        semantic_cache_ttl_seconds=90 * 86400,
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    embedder = HashingEmbedder()
    store = LocalHybridVectorStore(index_path=tmp_path / "vec.json")
    cache = SemanticCache(embedder=embedder, settings=cfg, db=db)

    # Initial baseline ingestion
    s0 = ingest_compliance_documents(docs_dir, embedder, store, cfg, db=db, semantic_cache=cache)
    assert s0.documents_processed == 2
    assert s0.invalidated_cache_entries == 0

    q_doc_a = "What does compliance document A require for reefer pre-trip inspection?"
    q_doc_b = "What does compliance document B require for sanitary customs clearance?"
    q_shp_only = "Where is shipment SHP-2026-1004 right now?"

    cache.store("tenant-acme", "user1", q_doc_a, {"answer": "Answer citing doc A"}, document_ids=[doc_a])
    cache.store("tenant-acme", "user1", q_doc_b, {"answer": "Answer citing doc B"}, document_ids=[doc_b])
    cache.store(
        "tenant-acme",
        "user1",
        q_shp_only,
        {"answer": "Shipment-only answer"},
        shipment_ids=["SHP-2026-1004"],
    )

    # Re-ingesting unchanged PDFs does NOT invalidate anything
    s_same = ingest_compliance_documents(docs_dir, embedder, store, cfg, db=db, semantic_cache=cache)
    assert s_same.changed_documents == []
    assert cache.lookup("tenant-acme", "user1", q_doc_a).hit is True
    assert cache.lookup("tenant-acme", "user1", q_doc_b).hit is True
    assert cache.lookup("tenant-acme", "user1", q_shp_only).hit is True

    # Modify doc_a bytes (append harmless PDF comment) -> invalidates doc_a entry ONLY
    target_pdf = docs_dir / doc_a
    target_pdf.write_bytes(target_pdf.read_bytes() + b"\n% updated fictional policy revision 2\n")

    s_mod = ingest_compliance_documents(docs_dir, embedder, store, cfg, db=db, semantic_cache=cache)
    assert doc_a in s_mod.changed_documents
    assert s_mod.invalidated_cache_entries == 1
    assert cache.lookup("tenant-acme", "user1", q_doc_a).hit is False
    assert cache.lookup("tenant-acme", "user1", q_doc_b).hit is True
    assert cache.lookup("tenant-acme", "user1", q_shp_only).hit is True


def test_orchestrator_with_database_cache_enforces_output_guardrails_and_followup_bypass(
    test_settings: Settings, tmp_path: Path
):
    cfg = test_settings.model_copy(
        update={
            "log_to_file": False,
            "storage_backend": "sqlite",
            "sqlite_db_path": str(tmp_path / "orch_db_cache.db"),
            "local_vector_index_path": str(tmp_path / "orch_vec.json"),
            "cache_backend": "database",
            "llm_provider": "demo",
            "local_auth_required": False,
            "durable_checkpoints_enabled": False,
        }
    )
    container = build_container(settings=cfg, auto_bootstrap=True)

    # 1. End-to-end cache creation + reuse + context-dependent follow-up bypass
    q1 = "What is the status of shipment SHP-2026-1004?"
    r1 = container.orchestrator.run(ChatRequest(message=q1, tenant_id="tenant-acme", user_id="user1"))
    assert r1.cache_status == "MISS"

    r2 = container.orchestrator.run(ChatRequest(message=q1, tenant_id="tenant-acme", user_id="user1"))
    assert r2.cache_status == "HIT"

    r_follow = container.orchestrator.run(
        ChatRequest(
            message="What about its weather?",
            tenant_id="tenant-acme",
            user_id="user1",
            conversation_id=r1.conversation_id,
        )
    )
    assert r_follow.cache_status == "BYPASS_CONTEXTUAL"

    # 2. Output guardrails still scrub PII/secrets on database cache HITs
    q_pii = "Check custom note for Rotterdam reefer terminal"
    container.semantic_cache.store(
        tenant_id="tenant-acme",
        user_id="user1",
        question=q_pii,
        payload={"answer": "Contact ops@example.com with token gsk_secretleakedtoken123456"},
    )
    r_scrub = container.orchestrator.run(
        ChatRequest(message=q_pii, tenant_id="tenant-acme", user_id="user1")
    )
    assert r_scrub.cache_status == "HIT"
    assert "ops@example.com" not in r_scrub.answer
    assert "gsk_secretleakedtoken123456" not in r_scrub.answer
    assert r_scrub.guardrails.pii_redacted is True


def test_source_aware_tiered_cache_ttls_and_volatile_bypass(test_settings: Settings, tmp_path: Path):
    cfg = test_settings.model_copy(
        update={
            "storage_backend": "sqlite",
            "sqlite_db_path": str(tmp_path / "tiered_ttl.db"),
            "local_vector_index_path": str(tmp_path / "tiered_vec.json"),
            "cache_backend": "database",
            "semantic_cache_ttl_seconds": 90 * 86400,
            "semantic_cache_shipment_ttl_seconds": 900,
            "semantic_cache_weather_ttl_seconds": 600,
            "semantic_cache_web_search_ttl_seconds": 0,
            "local_auth_required": False,
            "durable_checkpoints_enabled": False,
        }
    )

    # Unit checks for resolve_cache_ttl_seconds
    assert resolve_cache_ttl_seconds(["compliance_rag_tool"], cfg) == 90 * 86400
    assert resolve_cache_ttl_seconds(["shipment_tool"], cfg) == 900
    assert resolve_cache_ttl_seconds(["weather_tool"], cfg) == 600
    assert resolve_cache_ttl_seconds(["shipment_tool", "weather_tool", "compliance_rag_tool"], cfg) == 600
    assert resolve_cache_ttl_seconds(["web_search_tool"], cfg) is None
    assert resolve_cache_ttl_seconds(["shipment_tool", "web_search_tool"], cfg) is None

    # End-to-end check: web_search_tool response is NOT cached; weather response gets 10m TTL
    container = build_container(settings=cfg, auto_bootstrap=True)
    try:
        q_news = "What are the latest maritime port congestion news advisories for Rotterdam?"
        r_news1 = container.orchestrator.run(
            ChatRequest(message=q_news, tenant_id="tenant-acme", user_id="user1")
        )
        assert r_news1.cache_status == "MISS"
        r_news2 = container.orchestrator.run(
            ChatRequest(message=q_news, tenant_id="tenant-acme", user_id="user1")
        )
        # Web search bypassed caching -> 2nd identical query is still MISS
        assert r_news2.cache_status == "MISS"

        q_wx = "Check marine storm weather forecast at Rotterdam port."
        container.orchestrator.run(
            ChatRequest(message=q_wx, tenant_id="tenant-acme", user_id="user1")
        )
        with container.db.write_connection() as conn:
            row = container.db.execute_fetchone(
                conn,
                "SELECT created_at, expires_at, expires_at_epoch FROM semantic_cache WHERE question = %s",
                (q_wx,),
            )
        assert row is not None
        from datetime import datetime

        ttl_actual = (
            datetime.fromisoformat(row["expires_at"]) - datetime.fromisoformat(row["created_at"])
        ).total_seconds()
        assert 590 <= ttl_actual <= 610  # 10 minutes, NOT 90 days
    finally:
        container.event_logger.stop()


def test_legacy_90_day_cached_entries_are_reconciled_to_source_aware_ttls(tmp_path: Path):
    cfg = Settings(
        _env_file=None,
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "legacy_ttl.db"),
        cache_backend="database",
        semantic_cache_ttl_seconds=90 * 86400,
        semantic_cache_shipment_ttl_seconds=900,
        semantic_cache_weather_ttl_seconds=600,
        semantic_cache_web_search_ttl_seconds=0,
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    cache = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db)

    # Simulate 3 legacy rows inserted with the old uniform 90-day TTL
    k_web = cache.store(
        "tenant-acme",
        "user1",
        "Latest Rotterdam congestion news",
        {"answer": "Old news", "tool_calls": [{"tool_name": "web_search_tool"}]},
        ttl_seconds=90 * 86400,
    )
    k_shp = cache.store(
        "tenant-acme",
        "user1",
        "Status of SHP-2026-1004",
        {"answer": "Old shipment status", "tool_calls": [{"tool_name": "shipment_tool"}]},
        shipment_ids=["SHP-2026-1004"],
        ttl_seconds=90 * 86400,
    )
    k_sop = cache.store(
        "tenant-acme",
        "user1",
        "Required storage temperature for pasteurized milk",
        {"answer": "0C to +4C", "tool_calls": [{"tool_name": "compliance_rag_tool"}]},
        ttl_seconds=90 * 86400,
    )
    assert k_web and k_shp and k_sop

    deleted, shortened = cache.reconcile_legacy_ttls()
    assert deleted == 1  # legacy web_search_tool row deleted (TTL=0)
    assert shortened == 1  # legacy shipment_tool row shortened from 90d -> 15m

    with db.write_connection() as conn:
        assert db.execute_fetchone(conn, "SELECT 1 FROM semantic_cache WHERE cache_key = %s", (k_web,)) is None
        shp_row = db.execute_fetchone(conn, "SELECT created_at, expires_at FROM semantic_cache WHERE cache_key = %s", (k_shp,))
        sop_row = db.execute_fetchone(conn, "SELECT created_at, expires_at FROM semantic_cache WHERE cache_key = %s", (k_sop,))

    from datetime import datetime

    shp_ttl = (datetime.fromisoformat(shp_row["expires_at"]) - datetime.fromisoformat(shp_row["created_at"])).total_seconds()
    sop_ttl = (datetime.fromisoformat(sop_row["expires_at"]) - datetime.fromisoformat(sop_row["created_at"])).total_seconds()
    assert 890 <= shp_ttl <= 910  # shortened to 15 minutes
    assert sop_ttl >= 89 * 86400  # compliance-only retains 90 days
