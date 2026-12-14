"""Tests for exception handling across auth, DB, RAG, cache, and unexpected API errors."""

from __future__ import annotations

import logging
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from routewise.api.routes import create_app
from routewise.cache.semantic_cache import SemanticCache
from routewise.config import PROJECT_ROOT, Settings
from routewise.rag.embeddings import HashingEmbedder
from routewise.rag.ingestion import ingest_compliance_documents
from routewise.rag.retriever import ComplianceRetriever
from routewise.rag.vector_store import LocalHybridVectorStore


class _RecordCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_failed_login_logs_warning_without_password(api_client):
    cap = _RecordCapture()
    auth_logger = logging.getLogger("routewise.auth.local_auth")
    auth_logger.addHandler(cap)
    try:
        secret_attempt = "WrongSecretAttempt-998877!"
        resp = api_client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": secret_attempt},
        )
        assert resp.status_code == 401
        assert secret_attempt not in resp.text
    finally:
        auth_logger.removeHandler(cap)

    failed_events = [r for r in cap.records if getattr(r, "event", "") == "jwt_login_failed"]
    assert len(failed_events) == 1
    assert secret_attempt not in failed_events[0].getMessage()


def test_database_error_returns_safe_503_without_connection_string(test_settings: Settings, monkeypatch):
    app = create_app(settings=test_settings, auto_bootstrap=True)
    with TestClient(app, raise_server_exceptions=False) as client:
        creds_text = Path(test_settings.local_creds_json_path).read_text(encoding="utf-8")
        import json

        creds = json.loads(creds_text)
        tok = client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": creds["user1"]},
        ).json()["session_token"]

        def _broken_shipments(*_a, **_kw):
            raise sqlite3.OperationalError(
                "could not connect to postgresql://neondb_owner:SuperSecretDbPass@host/neondb"
            )

        monkeypatch.setattr(app.state.container.shipment_repo, "list_for_tenant", _broken_shipments)
        resp = client.get("/api/v1/shipments", headers={"Authorization": f"Bearer {tok}"})
        assert resp.status_code == 503
        assert "temporarily unavailable" in resp.json()["detail"].lower()
        assert "SuperSecretDbPass" not in resp.text
        assert "neondb_owner" not in resp.text


def test_value_error_and_unexpected_500_never_expose_secrets(test_settings: Settings, monkeypatch):
    app = create_app(settings=test_settings, auto_bootstrap=True)
    with TestClient(app, raise_server_exceptions=False) as client:
        import json

        creds = json.loads(Path(test_settings.local_creds_json_path).read_text(encoding="utf-8"))
        tok = client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": creds["user1"]},
        ).json()["session_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        # 1. ValueError containing an accidental key -> scrubbed in 400 detail
        def _val_err(*_a, **_kw):
            raise ValueError("Bad config with key gsk_abcdefghijkl1234567890")

        monkeypatch.setattr(app.state.container.shipment_repo, "list_for_tenant", _val_err)
        r400 = client.get("/api/v1/shipments", headers=hdr)
        assert r400.status_code == 400
        assert "gsk_abcdefghijkl1234567890" not in r400.text
        assert "[REDACTED_GROQ_KEY]" in r400.text

        # 2. Unexpected RuntimeError -> generic 500 with zero internal detail
        def _runtime_err(*_a, **_kw):
            raise RuntimeError("Internal failure with token glc_abcdefghijkl1234567890")

        monkeypatch.setattr(app.state.container.shipment_repo, "list_for_tenant", _runtime_err)
        r500 = client.get("/api/v1/shipments", headers=hdr)
        assert r500.status_code == 500
        assert "glc_abcdefghijkl1234567890" not in r500.text
        assert "RuntimeError" not in r500.text


def test_corrupted_pdf_is_skipped_and_valid_pdfs_still_ingest(test_settings: Settings, tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    # Copy one valid fictional PDF and add one corrupted PDF
    valid_src = next((PROJECT_ROOT / "data" / "compliance_docs").glob("*.pdf"))
    shutil.copy2(valid_src, docs_dir / valid_src.name)
    (docs_dir / "corrupted_bad.pdf").write_bytes(b"%PDF-1.4\nNOT_A_VALID_PDF_STREAM")

    embedder = HashingEmbedder(dimension=384)
    store = LocalHybridVectorStore(index_path=tmp_path / "idx.json")
    summary = ingest_compliance_documents(docs_dir, embedder, store, test_settings)

    assert summary.documents_processed == 1
    assert summary.chunks_indexed > 0


def test_retriever_handles_store_and_reranker_failures_gracefully(test_settings: Settings):
    embedder = HashingEmbedder(dimension=384)

    # 1. Broken vector store -> returns safe empty RetrievalResult (triggers HITL downstream)
    broken_store = SimpleNamespace(
        backend_name="broken",
        hybrid_search=lambda **_kw: (_ for _ in ()).throw(ConnectionError("weaviate down")),
    )
    ret = ComplianceRetriever(embedder=embedder, store=broken_store, settings=test_settings)
    res = ret.retrieve("What temperature is required for milk?")
    assert res.has_sufficient_evidence is False
    assert res.hits == []
    assert res.reranker_used == "error_fallback"


def test_redis_runtime_errors_degrade_safely_without_leaking_credentials(test_settings: Settings):
    cache = SemanticCache(embedder=HashingEmbedder(dimension=384), settings=test_settings)

    def _redis_boom(*_a, **_kw):
        raise ConnectionError("redis://default:TopSecretRedisPass@redis-host:6379/0")

    cache._redis = SimpleNamespace(
        execute_command=_redis_boom,
        scan_iter=_redis_boom,
        pipeline=_redis_boom,
        smembers=_redis_boom,
        ping=_redis_boom,
    )
    cache._redisearch_available = True

    cap = _RecordCapture()
    cache_logger = logging.getLogger("routewise.cache.semantic_cache")
    cache_logger.addHandler(cap)
    try:
        miss = cache.lookup("tenant-acme", "user1", "shipment status?")
        assert miss.hit is False and miss.status == "MISS"
        assert cache.store("tenant-acme", "user1", "q", {"answer": "a"}, ["SHP-2026-1001"]) is None
        assert cache.invalidate_by_shipment("tenant-acme", "SHP-2026-1001") == 0
        ok, details = cache.health_check()
        assert ok is False and "TopSecretRedisPass" not in details
    finally:
        cache_logger.removeHandler(cap)

    for rec in cap.records:
        assert "TopSecretRedisPass" not in rec.getMessage()


def test_database_cache_runtime_errors_degrade_safely_without_leaking_credentials(
    test_settings: Settings, tmp_path: Path
):
    from contextlib import contextmanager

    db_cfg = test_settings.model_copy(
        update={
            "cache_backend": "database",
            "sqlite_db_path": str(tmp_path / "cache_err.db"),
        }
    )
    cache = SemanticCache(embedder=HashingEmbedder(dimension=384), settings=db_cfg)

    @contextmanager
    def _db_boom():
        raise sqlite3.OperationalError(
            "connection failed: postgresql://neondb_owner:UltraSecretNeonPass@ep-host/neondb"
        )
        yield

    assert cache._db is not None
    cache._db.write_connection = _db_boom  # type: ignore[method-assign]

    cap = _RecordCapture()
    cache_logger = logging.getLogger("routewise.cache.semantic_cache")
    cache_logger.addHandler(cap)
    try:
        miss = cache.lookup("tenant-acme", "user1", "shipment status?")
        assert miss.hit is False and miss.status == "MISS"
        assert cache.store("tenant-acme", "user1", "q", {"answer": "a"}, ["SHP-2026-1001"]) is None
        assert cache.invalidate_by_shipment("tenant-acme", "SHP-2026-1001") == 0
        assert cache.cleanup_expired() == 0
        ok, details = cache.health_check()
        assert ok is False and "UltraSecretNeonPass" not in details
    finally:
        cache_logger.removeHandler(cap)

    for rec in cap.records:
        assert "UltraSecretNeonPass" not in rec.getMessage()
