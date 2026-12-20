"""Multi-instance coordination tests (2 local FastAPI processes + real PostgreSQL advisory locks when configured)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from routewise.api.traffic import LoadShedError, TrafficController
from routewise.cache.semantic_cache import SemanticCache
from routewise.config import Settings
from routewise.rag.embeddings import HashingEmbedder
from routewise.storage.database import DatabaseManager


class _FakePgAdvisoryDB:
    """Thread-safe in-memory emulator of PostgreSQL session advisory locks for unit testing."""

    backend = "postgresql"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: set[tuple[int, int]] = set()

    @contextmanager
    def write_connection(self, connect_timeout: int = 2):
        yield object()

    def execute_fetchone(self, _conn, sql: str, params=()):
        ns, key = int(params[0]), int(params[1])
        with self._lock:
            if "pg_try_advisory_lock" in sql:
                if (ns, key) in self._held:
                    return {"locked": False}
                self._held.add((ns, key))
                return {"locked": True}
            if "pg_advisory_unlock" in sql:
                self._held.discard((ns, key))
                return {"pg_advisory_unlock": True}
        return None


@pytest.mark.asyncio
async def test_two_instances_shared_pg_advisory_locks_enforce_global_limit():
    shared_db = _FakePgAdvisoryDB()
    cfg = Settings(
        _env_file=None,
        traffic_control_enabled=True,
        traffic_max_concurrent_requests=5,
        traffic_max_queue_size=5,
        traffic_max_queue_wait_seconds=1.0,
        traffic_distributed_pg_locks_enabled=True,
        traffic_distributed_max_slots=2,
    )
    inst_a = TrafficController(cfg, db=shared_db)  # type: ignore[arg-type]
    inst_b = TrafficController(cfg, db=shared_db)  # type: ignore[arg-type]
    assert inst_a.distributed_enabled is True
    assert inst_b.distributed_enabled is True

    gate = asyncio.Event()

    async def _hold(tc: TrafficController):
        async with tc.admit("/api/v1/chat"):
            await gate.wait()

    # Instance A holds slot 0, Instance B holds slot 1 -> global limit (2) reached
    t1 = asyncio.create_task(_hold(inst_a))
    t2 = asyncio.create_task(_hold(inst_b))
    await asyncio.sleep(0.05)

    # 3rd concurrent request on Instance B is shed with distributed_busy
    with pytest.raises(LoadShedError) as exc:
        async with inst_b.admit("/api/v1/chat"):
            pass
    assert exc.value.reason == "distributed_busy"

    # Release slots -> Instance B admits cleanly again
    gate.set()
    await asyncio.gather(t1, t2)
    async with inst_b.admit("/api/v1/chat"):
        pass


def test_two_local_backend_processes_share_database_cache_and_conversations():
    """Spawn 2 real FastAPI uvicorn processes sharing one database and verify cross-instance state."""
    pg_url = os.getenv("TEST_POSTGRES_URL", "").strip()
    with tempfile.TemporaryDirectory(prefix="rw_multi_inst_", ignore_cleanup_errors=True) as tmp:
        base_env = os.environ.copy()
        base_env.update(
            {
                "APP_ENV": "local",
                "LOG_TO_FILE": "false",
                "STORAGE_BACKEND": "postgresql" if pg_url else "sqlite",
                "DATABASE_URL": pg_url or "postgresql://unused@localhost:5432/unused",
                "SQLITE_DB_PATH": os.path.join(tmp, "shared.db"),
                "VECTOR_STORE_BACKEND": "database",
                "CACHE_BACKEND": "database",
                "LLM_PROVIDER": "demo",
                "WEATHER_PROVIDER": "mock",
                "WEB_SEARCH_PROVIDER": "mock",
                "LANGSMITH_TRACING": "false",
                "DURABLE_CHECKPOINTS_ENABLED": "false",
                "TRAFFIC_DISTRIBUTED_PG_LOCKS_ENABLED": "true" if pg_url else "false",
                "LOCAL_CREDS_JSON_PATH": os.path.join(tmp, "creds.json"),
                "LOCAL_CREDS_TXT_PATH": os.path.join(tmp, "creds.txt"),
                "LOCAL_JWT_SECRET_PATH": os.path.join(tmp, "jwt.key"),
            }
        )
        p1 = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8093", "--log-level", "error"],
            env=base_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        p2: subprocess.Popen | None = None
        try:
            # Wait for Instance 1 to finish bootstrapping schema/users/docs before starting Instance 2
            ready1 = False
            for _ in range(60):
                try:
                    if httpx.get("http://127.0.0.1:8093/health", timeout=2).status_code == 200:
                        ready1 = True
                        break
                except Exception:
                    time.sleep(0.25)
            assert ready1, "Instance 1 on port 8093 failed to start"

            p2 = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8094", "--log-level", "error"],
                env=base_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            ready2 = False
            for _ in range(60):
                try:
                    if httpx.get("http://127.0.0.1:8094/health", timeout=2).status_code == 200:
                        ready2 = True
                        break
                except Exception:
                    time.sleep(0.25)
            assert ready2, "Instance 2 on port 8094 failed to start"

            creds = json.loads(Path(base_env["LOCAL_CREDS_JSON_PATH"]).read_text(encoding="utf-8"))
            tok = httpx.post(
                "http://127.0.0.1:8093/api/v1/auth/login",
                json={"username": "user1", "password": creds["user1"]},
                timeout=10,
            ).json()["session_token"]
            hdr = {"Authorization": f"Bearer {tok}"}

            # Query on Instance 1 (port 8093) -> MISS, writes to shared DB
            q = "What is the required storage temperature for pasteurized whole milk?"
            r1 = httpx.post("http://127.0.0.1:8093/api/v1/chat", json={"message": q}, headers=hdr, timeout=15).json()
            assert r1["cache_status"] == "MISS"

            # Same query on Instance 2 (port 8094) -> HIT from shared DB!
            r2 = httpx.post("http://127.0.0.1:8094/api/v1/chat", json={"message": q}, headers=hdr, timeout=15).json()
            assert r2["cache_status"] == "HIT"

            # Conversation created on Instance 1 is readable from Instance 2
            conv_resp = httpx.get(
                f"http://127.0.0.1:8094/api/v1/conversations/{r1['conversation_id']}",
                headers=hdr,
                timeout=10,
            )
            assert conv_resp.status_code == 200
            assert len(conv_resp.json()["messages"]) == 2
        finally:
            for proc in (p1, p2):
                if proc is None:
                    continue
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()


@pytest.mark.asyncio
async def test_real_postgresql_distributed_advisory_locks_and_singleflight():
    """Runs against a real PostgreSQL + pgvector database when TEST_POSTGRES_URL is set (e.g., CI Job 4)."""
    pg_url = os.getenv("TEST_POSTGRES_URL", "").strip()
    if not pg_url:
        pytest.skip("TEST_POSTGRES_URL not set (runs automatically in CI Job 4 with pgvector/pgvector:pg16).")

    cfg = Settings(
        _env_file=None,
        storage_backend="postgresql",
        database_url=pg_url,
        cache_backend="database",
        traffic_control_enabled=True,
        traffic_max_concurrent_requests=5,
        traffic_max_queue_size=5,
        traffic_max_queue_wait_seconds=1.0,
        traffic_distributed_pg_locks_enabled=True,
        traffic_distributed_max_slots=2,
    )
    db_a = DatabaseManager(cfg)
    db_a.init_schema()
    db_b = DatabaseManager(cfg)
    assert db_a.pgvector_enabled is True

    tc_a = TrafficController(cfg, db=db_a)
    tc_b = TrafficController(cfg, db=db_b)
    gate = asyncio.Event()

    async def _hold(tc: TrafficController):
        async with tc.admit("/api/v1/chat"):
            await gate.wait()

    t1 = asyncio.create_task(_hold(tc_a))
    t2 = asyncio.create_task(_hold(tc_b))
    await asyncio.sleep(0.15)

    with pytest.raises(LoadShedError) as exc:
        async with tc_b.admit("/api/v1/chat"):
            pass
    assert exc.value.reason == "distributed_busy"

    gate.set()
    await asyncio.gather(t1, t2)

    # Verify cross-instance pgvector semantic cache & distributed single-flight on real Postgres
    cache_a = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db_a)
    cache_b = SemanticCache(embedder=HashingEmbedder(), settings=cfg, db=db_b)
    q = "Check real PostgreSQL multi-instance pgvector cache entry"
    with cache_a.single_flight("tenant-acme", "user1", q) as is_leader:
        assert is_leader is True
        cache_a.store("tenant-acme", "user1", q, {"answer": "Cached in real Postgres pgvector"})
    hit_b = cache_b.lookup("tenant-acme", "user1", q)
    assert hit_b.hit is True
    assert hit_b.payload["answer"] == "Cached in real Postgres pgvector"

    db_a.dispose()
    db_b.dispose()
