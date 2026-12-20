"""Tenant- and user-isolated Semantic Cache backed by PostgreSQL (pgvector), SQLite, Redis, or memory.

Backend modes (`CACHE_BACKEND`):
1. `database` / `postgresql` (default for local persistence and online Neon PostgreSQL deployment):
   - Stores cached questions, embeddings, answers, tenant_id, user_id, shipment_ids,
     document_ids, created_at, and expires_at (90-day default TTL) in the dedicated
     `semantic_cache` table without modifying `shipments` or `conversations`.
   - When connected to PostgreSQL with the `pgvector` extension available (such as Neon),
     similarity search executes natively inside PostgreSQL using cosine distance
     (`1.0 - (embedding <=> query_vec::vector)`) backed by an HNSW index
     (`vector_cosine_ops`) and strict `tenant_id` + `user_id` + `expires_at > NOW()` filters.
   - When connected to SQLite or a PostgreSQL server without `pgvector`, vectors are read
     from `embedding_json` for `(tenant_id, user_id)` active entries and scored with
     NumPy cosine similarity.
2. `redis` (optional):
   - Uses Redis Stack RediSearch KNN (`FT.SEARCH`) when available, or Redis Hashes + NumPy.
3. `memory` (fast ephemeral mode for isolated unit tests):
   - In-process dictionary with identical isolation, TTL, follow-up bypass, and invalidation.

Automatic invalidation design:
- Direct or application-driven `INSERT`, `UPDATE` (with changed columns), or `DELETE` on
  `shipments` fires the database trigger `trg_shipments_invalidate_semantic_cache`,
  atomically removing affected rows in `semantic_cache` even below the 90-day TTL.
- Compliance PDF additions, edits, or removals detected via SHA-256 digests in
  `compliance_document_versions` during ingestion or startup invoke
  `invalidate_by_documents()` to purge stale compliance cache rows immediately.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np

from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.rag.embeddings import BaseEmbedder

if TYPE_CHECKING:
    from routewise.storage.database import DatabaseManager

logger = get_logger("routewise.cache.semantic_cache")

ALL_SHIPMENTS_TAG = "__ALL_SHIPMENTS__"
ALL_COMPLIANCE_DOCS_TAG = "__ALL_COMPLIANCE_DOCS__"

_SHIPMENT_ID_RE = re.compile(r"\bSHP-\d{4}-\d{4}\b", re.IGNORECASE)
_FOLLOWUP_PATTERNS = re.compile(
    r"\b(it|its|that|this|those|them|there|same|above|previous|also|and\s+what\s+about|"
    r"what\s+about\s+the\s+(weather|customs|risk|compliance)|how\s+about)\b",
    re.IGNORECASE,
)


def is_context_dependent_followup(question: str, has_prior_turns: bool) -> bool:
    """Detect follow-up prompts that depend on earlier conversation turns.

    To avoid unsafe or misleading semantic cache hits (for example, "What about its weather?"
    matching a different shipment from an earlier conversation), semantic caching is bypassed
    whenever prior turns exist and the query relies on pronouns or ellipsis without naming
    an explicit shipment ID.
    """
    if not has_prior_turns:
        return False
    stripped = question.strip()
    has_explicit_shipment = bool(_SHIPMENT_ID_RE.search(stripped))
    if has_explicit_shipment:
        return False
    if _FOLLOWUP_PATTERNS.search(stripped):
        return True
    return len(stripped.split()) <= 5


@dataclass
class CacheEntry:
    cache_key: str
    tenant_id: str
    user_id: str
    question: str
    vector: list[float]
    payload: dict[str, Any]
    shipment_ids: list[str] = field(default_factory=list)
    document_ids: list[str] = field(default_factory=list)
    created_at: float = 0.0
    expires_at: float = 0.0


@dataclass
class CacheLookupResult:
    hit: bool
    status: str  # HIT | MISS | BYPASS_CONTEXTUAL | BYPASS_REQUESTED | DISABLED
    similarity: float | None = None
    payload: dict[str, Any] | None = None
    cache_key: str | None = None


def resolve_cache_ttl_seconds(tool_names: list[str], settings: Settings) -> int | None:
    """Compute source-aware TTL for a cached response based on which tools were used.

    - Compliance-only answers use the full `semantic_cache_ttl_seconds` (90 days).
    - Shipment answers use `semantic_cache_shipment_ttl_seconds` (15 minutes).
    - Weather answers use `semantic_cache_weather_ttl_seconds` (10 minutes).
    - Web-search answers use `semantic_cache_web_search_ttl_seconds` (0 = bypass cache).
    - Multi-tool answers take the shortest TTL; if any tool has TTL 0, returns None (do not cache).
    """
    if not tool_names:
        return None
    tool_ttls: list[int] = []
    for name in tool_names:
        if name == "web_search_tool":
            tool_ttls.append(int(settings.semantic_cache_web_search_ttl_seconds))
        elif name == "weather_tool":
            tool_ttls.append(int(settings.semantic_cache_weather_ttl_seconds))
        elif name == "shipment_tool":
            tool_ttls.append(int(settings.semantic_cache_shipment_ttl_seconds))
        elif name == "compliance_rag_tool":
            tool_ttls.append(int(settings.semantic_cache_ttl_seconds))
        else:
            tool_ttls.append(int(settings.semantic_cache_shipment_ttl_seconds))
    shortest = min(tool_ttls)
    return None if shortest <= 0 else shortest


class SemanticCache:
    """Unified semantic cache supporting PostgreSQL (pgvector), SQLite, Redis, and memory."""

    INDEX_NAME = "idx:routewise_semcache"
    PGVECTOR_FIXED_DIM = 384

    def __init__(
        self,
        embedder: BaseEmbedder,
        settings: Settings,
        db: DatabaseManager | None = None,
    ) -> None:
        self.embedder = embedder
        self.settings = settings
        self.enabled = settings.semantic_cache_enabled
        self.threshold = settings.semantic_cache_threshold
        self.ttl: float = float(settings.semantic_cache_ttl_seconds)
        self.cleanup_interval_seconds: float = float(
            getattr(settings, "semantic_cache_cleanup_interval_seconds", 300)
        )
        self._last_cleanup_monotonic: float = 0.0

        self.backend_name = "memory"
        self._db: DatabaseManager | None = None
        self._redis = None
        self._redisearch_available = False

        # Single-flight deduplication state (prevents concurrent duplicate LLM/tool work)
        self._sf_lock = threading.Lock()
        self._sf_inflight: dict[str, threading.Event] = {}
        self.singleflight_timeout_seconds: float = float(
            getattr(settings, "semantic_cache_singleflight_timeout_seconds", 10.0)
        )
        self.distributed_singleflight: bool = bool(
            getattr(settings, "traffic_distributed_pg_locks_enabled", False)
        )
        self.singleflight_coalesced_count: int = 0

        # Ephemeral store (used when CACHE_BACKEND=memory or external cache unreachable)
        self._mem_entries: dict[str, CacheEntry] = {}
        self._mem_shipment_idx: dict[tuple[str, str], set[str]] = {}
        self._mem_doc_idx: dict[str, set[str]] = {}

        if settings.cache_backend in ("database", "postgresql"):
            self._init_database(db)
        elif settings.cache_backend == "redis":
            self._init_redis(settings.redis_url)

    def _init_database(self, db: DatabaseManager | None) -> None:
        try:
            if db is None:
                from routewise.storage.database import DatabaseManager

                db = DatabaseManager(self.settings)
                db.init_schema()
            self._db = db
            if db.backend == "postgresql":
                if db.pgvector_enabled and self.embedder.dimension == self.PGVECTOR_FIXED_DIM:
                    self.backend_name = "postgresql_pgvector"
                else:
                    self.backend_name = "postgresql_jsonb_cosine"
            else:
                self.backend_name = "sqlite_cosine"

            if self.enabled:
                self.reconcile_legacy_ttls()
                self.cleanup_expired()
            logger.info(
                "SemanticCache initialized on database backend (%s, ttl=%ds)",
                self.backend_name,
                int(self.ttl),
            )
        except Exception as exc:
            logger.warning(
                "Database semantic cache initialization failed (%s); falling back to memory.",
                type(exc).__name__,
                extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
            )
            self._db = None
            self.backend_name = "memory_fallback"

    def _init_redis(self, redis_url: str) -> None:
        try:
            import redis

            client = redis.Redis.from_url(redis_url, decode_responses=False, socket_connect_timeout=2)
            client.ping()
            self._redis = client
            self._redisearch_available = self._ensure_redisearch_index(client)
            self.backend_name = (
                "redis_stack_redisearch" if self._redisearch_available else "redis_hash_cosine"
            )
            logger.info("SemanticCache connected to Redis (%s)", self.backend_name)
        except Exception as exc:
            logger.warning(
                "Redis requested but unreachable (%s); falling back to in-memory SemanticCache.",
                type(exc).__name__,
            )
            self._redis = None
            self.backend_name = "memory_fallback"

    def _ensure_redisearch_index(self, client: Any) -> bool:
        try:
            existing = client.execute_command("FT._LIST")
            names = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in existing]
            if self.INDEX_NAME not in names:
                client.execute_command(
                    "FT.CREATE",
                    self.INDEX_NAME,
                    "ON",
                    "HASH",
                    "PREFIX",
                    "1",
                    "rw:sc:",
                    "SCHEMA",
                    "tenant_id",
                    "TAG",
                    "user_id",
                    "TAG",
                    "embedding",
                    "VECTOR",
                    "FLAT",
                    "6",
                    "TYPE",
                    "FLOAT32",
                    "DIM",
                    str(self.embedder.dimension),
                    "DISTANCE_METRIC",
                    "COSINE",
                )
            return True
        except Exception as exc:
            logger.info("RediSearch module not available (%s); using Redis hash cosine mode.", exc)
            return False

    def _use_pgvector(self, vec_dim: int) -> bool:
        return bool(
            self._db is not None
            and self._db.backend == "postgresql"
            and self._db.pgvector_enabled
            and vec_dim == self.PGVECTOR_FIXED_DIM
        )

    @staticmethod
    def _format_pgvector(vec: list[float]) -> str:
        return "[" + ",".join(f"{float(v):.7f}" for v in vec) + "]"

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        if va.shape != vb.shape:
            return 0.0
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom < 1e-12:
            return 0.0
        return float(np.dot(va, vb) / denom)

    @staticmethod
    def _escape_tag(val: str) -> str:
        return re.sub(r"([^A-Za-z0-9_])", r"\\\1", val)

    def _maybe_cleanup_expired(self) -> None:
        now_mono = time.monotonic()
        if (now_mono - self._last_cleanup_monotonic) >= self.cleanup_interval_seconds:
            self._last_cleanup_monotonic = now_mono
            self.cleanup_expired()

    def _extract_entry_tools(
        self, payload: dict[str, Any], shipment_ids: list[str] | None = None
    ) -> list[str]:
        tools = [
            str(tc.get("tool_name") or "")
            for tc in (payload.get("tool_calls") or [])
            if isinstance(tc, dict) and tc.get("tool_name")
        ]
        if not tools and shipment_ids:
            tools = ["shipment_tool"]
        return tools

    def reconcile_legacy_ttls(self) -> tuple[int, int]:
        """Bring pre-existing cached rows into compliance with source-aware TTL rules.

        - Deletes rows whose tool mix is now non-cacheable (e.g., `web_search_tool` with TTL=0)
          or whose `created_at + source_ttl` is already in the past.
        - Shortens `expires_at` on older 90-day rows (e.g., legacy shipment or weather entries)
          whose remaining TTL exceeds the configured source-aware TTL.

        Returns `(deleted_count, shortened_count)`.
        """
        if self._db is None:
            return 0, 0

        now_epoch = time.time()
        now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
        deleted = 0
        shortened = 0

        try:
            with self._db.write_connection() as conn:
                if self._db.backend == "postgresql":
                    rows = self._db.execute_fetchall(
                        conn,
                        """
                        SELECT cache_key, payload_json, shipment_ids, created_at, expires_at
                        FROM semantic_cache
                        WHERE expires_at > %s
                        """,
                        (now_dt,),
                    )
                else:
                    rows = self._db.execute_fetchall(
                        conn,
                        """
                        SELECT cache_key, payload_json, shipment_ids, created_at, expires_at, expires_at_epoch
                        FROM semantic_cache
                        WHERE expires_at_epoch > %s
                        """,
                        (now_epoch,),
                    )

                for r in rows:
                    raw_p = r.get("payload_json")
                    payload = json.loads(raw_p) if isinstance(raw_p, str) else dict(raw_p or {})
                    raw_s = r.get("shipment_ids")
                    shp_ids = json.loads(raw_s) if isinstance(raw_s, str) else list(raw_s or [])
                    tools = self._extract_entry_tools(payload, shp_ids)
                    if not tools:
                        continue

                    max_ttl = resolve_cache_ttl_seconds(tools, self.settings)
                    created_val = r["created_at"]
                    created_dt = (
                        created_val
                        if isinstance(created_val, datetime)
                        else datetime.fromisoformat(str(created_val))
                    )
                    if created_dt.tzinfo is None:
                        created_dt = created_dt.replace(tzinfo=timezone.utc)
                    created_epoch = created_dt.timestamp()

                    if max_ttl is None:
                        self._db.execute_write(
                            conn,
                            "DELETE FROM semantic_cache WHERE cache_key = %s",
                            (r["cache_key"],),
                        )
                        deleted += 1
                        continue

                    capped_epoch = created_epoch + float(max_ttl)
                    if capped_epoch <= now_epoch:
                        self._db.execute_write(
                            conn,
                            "DELETE FROM semantic_cache WHERE cache_key = %s",
                            (r["cache_key"],),
                        )
                        deleted += 1
                        continue

                    exp_val = r["expires_at"]
                    exp_dt = (
                        exp_val
                        if isinstance(exp_val, datetime)
                        else datetime.fromisoformat(str(exp_val))
                    )
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                    if exp_dt.timestamp() > capped_epoch + 1.0:
                        capped_dt = datetime.fromtimestamp(capped_epoch, tz=timezone.utc)
                        if self._db.backend == "postgresql":
                            self._db.execute_write(
                                conn,
                                "UPDATE semantic_cache SET expires_at = %s WHERE cache_key = %s",
                                (capped_dt, r["cache_key"]),
                            )
                        else:
                            self._db.execute_write(
                                conn,
                                """
                                UPDATE semantic_cache
                                SET expires_at = %s, expires_at_epoch = %s
                                WHERE cache_key = %s
                                """,
                                (capped_dt.isoformat(), capped_epoch, r["cache_key"]),
                            )
                        shortened += 1

                conn.commit()
            if deleted or shortened:
                logger.info(
                    "Reconciled legacy semantic_cache TTLs: deleted=%d shortened=%d",
                    deleted,
                    shortened,
                    extra={"event": "semantic_cache_ttl_reconciled"},
                )
        except Exception as exc:
            logger.warning(
                "Legacy semantic_cache TTL reconciliation failed (%s).",
                type(exc).__name__,
                extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
            )
        return deleted, shortened

    def cleanup_expired(self) -> int:
        """Delete expired rows strictly from `semantic_cache` (never shipments or conversations)."""
        now_epoch = time.time()
        now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)

        if self._db is not None:
            try:
                with self._db.write_connection() as conn:
                    if self._db.backend == "postgresql":
                        removed = self._db.execute_write(
                            conn,
                            "DELETE FROM semantic_cache WHERE expires_at <= %s",
                            (now_dt,),
                        )
                    else:
                        removed = self._db.execute_write(
                            conn,
                            "DELETE FROM semantic_cache WHERE expires_at_epoch <= %s",
                            (now_epoch,),
                        )
                    conn.commit()
                self._last_cleanup_monotonic = time.monotonic()
                if removed > 0:
                    logger.info(
                        "Cleaned up %d expired semantic_cache entries.",
                        removed,
                        extra={"event": "semantic_cache_cleanup", "removed": removed},
                    )
                return removed
            except Exception as exc:
                logger.warning(
                    "Database semantic cache cleanup failed (%s).",
                    type(exc).__name__,
                    extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
                )
                return 0

        if self._redis is not None:
            # Redis enforces per-key TTL automatically via EXPIRE.
            return 0

        expired_keys = [k for k, e in self._mem_entries.items() if e.expires_at <= now_epoch]
        for k in expired_keys:
            self._delete_memory_key(k)
        return len(expired_keys)

    @staticmethod
    def _singleflight_key(tenant_id: str, user_id: str, question: str) -> str:
        norm_q = " ".join((question or "").strip().lower().split())
        digest = hashlib.sha256(f"{tenant_id}|{user_id}|{norm_q}".encode("utf-8")).hexdigest()
        return digest[:24]

    @contextmanager
    def single_flight(
        self, tenant_id: str, user_id: str, question: str
    ) -> Iterator[bool]:
        """Coordinate concurrent identical queries for `(tenant_id, user_id)`.

        Yields:
            `True` for the leader request that should compute and populate the cache.
            `False` for coalesced follower requests that waited for the leader and should
            re-check `lookup()` before falling back to fresh execution.
        """
        if not self.enabled:
            yield True
            return

        sf_key = self._singleflight_key(tenant_id, user_id, question)
        wait_event: threading.Event | None = None
        is_leader = False

        with self._sf_lock:
            existing = self._sf_inflight.get(sf_key)
            if existing is None:
                my_event = threading.Event()
                self._sf_inflight[sf_key] = my_event
                is_leader = True
            else:
                wait_event = existing

        if not is_leader and wait_event is not None:
            self.singleflight_coalesced_count += 1
            wait_event.wait(timeout=self.singleflight_timeout_seconds)
            yield False
            return

        # Optional multi-instance PostgreSQL advisory lock when distributed mode is enabled
        pg_lock_ctx = None
        pg_lock_conn = None
        pg_lock_id: int | None = None
        if self.distributed_singleflight and self._db is not None and self._db.backend == "postgresql":
            try:
                pg_lock_id = int(sf_key[:8], 16) % 2_000_000_000
                pg_lock_ctx = self._db.write_connection(connect_timeout=2)
                pg_lock_conn = pg_lock_ctx.__enter__()
                row = self._db.execute_fetchone(
                    pg_lock_conn,
                    "SELECT pg_try_advisory_lock(%s, %s) AS locked",
                    (720_200, pg_lock_id),
                )
                if not (row and row.get("locked")):
                    # Another replica is computing this exact key; brief bounded wait then follower re-check
                    pg_lock_ctx.__exit__(None, None, None)
                    pg_lock_ctx = None
                    pg_lock_conn = None
                    pg_lock_id = None
                    time.sleep(min(0.5, self.singleflight_timeout_seconds))
                    self.singleflight_coalesced_count += 1
                    try:
                        yield False
                    finally:
                        with self._sf_lock:
                            ev = self._sf_inflight.pop(sf_key, None)
                            if ev is not None:
                                ev.set()
                    return
            except Exception:
                pg_lock_ctx = None
                pg_lock_conn = None
                pg_lock_id = None

        try:
            yield True
        finally:
            if pg_lock_conn is not None and pg_lock_id is not None and self._db is not None:
                try:
                    self._db.execute_fetchone(
                        pg_lock_conn,
                        "SELECT pg_advisory_unlock(%s, %s)",
                        (720_200, pg_lock_id),
                    )
                except Exception:
                    pass
                try:
                    pg_lock_ctx.__exit__(None, None, None)
                except Exception:
                    pass
            with self._sf_lock:
                ev = self._sf_inflight.pop(sf_key, None)
                if ev is not None:
                    ev.set()

    def lookup(
        self,
        tenant_id: str,
        user_id: str,
        question: str,
        has_prior_turns: bool = False,
        bypass_requested: bool = False,
    ) -> CacheLookupResult:
        if not self.enabled:
            return CacheLookupResult(hit=False, status="DISABLED")
        if bypass_requested:
            logger.info("Semantic cache BYPASS_REQUESTED", extra={"cache_status": "BYPASS_REQUESTED"})
            return CacheLookupResult(hit=False, status="BYPASS_REQUESTED")
        if is_context_dependent_followup(question, has_prior_turns):
            logger.info("Semantic cache BYPASS_CONTEXTUAL", extra={"cache_status": "BYPASS_CONTEXTUAL"})
            return CacheLookupResult(hit=False, status="BYPASS_CONTEXTUAL")

        self._maybe_cleanup_expired()
        q_vec = self.embedder.embed_query(question)

        if self._db is not None:
            result = self._lookup_database(tenant_id, user_id, q_vec)
        elif self._redis is not None:
            result = (
                self._lookup_redisearch(tenant_id, user_id, q_vec)
                if self._redisearch_available
                else self._lookup_redis_hash(tenant_id, user_id, q_vec)
            )
        else:
            result = self._lookup_memory(tenant_id, user_id, q_vec)

        logger.info(
            "Semantic cache %s (similarity=%s, backend=%s)",
            result.status,
            f"{result.similarity:.4f}" if result.similarity is not None else "n/a",
            self.backend_name,
            extra={"cache_status": result.status, "tenant_id": tenant_id, "user_id": user_id},
        )
        return result

    def _lookup_database(
        self, tenant_id: str, user_id: str, q_vec: list[float]
    ) -> CacheLookupResult:
        assert self._db is not None
        now_epoch = time.time()
        now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
        vec_dim = len(q_vec)

        try:
            with self._db.write_connection() as conn:
                if self._use_pgvector(vec_dim):
                    vec_str = self._format_pgvector(q_vec)
                    row = self._db.execute_fetchone(
                        conn,
                        """
                        SELECT cache_key,
                               payload_json,
                               1.0 - (embedding <=> %s::vector) AS similarity
                        FROM semantic_cache
                        WHERE tenant_id = %s
                          AND user_id = %s
                          AND expires_at > %s
                          AND embedding IS NOT NULL
                          AND embedding_dim = %s
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT 1
                        """,
                        (vec_str, tenant_id, user_id, now_dt, vec_dim, vec_str),
                    )
                    if not row:
                        return CacheLookupResult(hit=False, status="MISS")
                    sim = max(0.0, float(row["similarity"]))
                    raw_payload = row["payload_json"]
                    payload = (
                        json.loads(raw_payload)
                        if isinstance(raw_payload, str)
                        else dict(raw_payload)
                    )
                    if sim >= self.threshold:
                        return CacheLookupResult(
                            hit=True,
                            status="HIT",
                            similarity=round(sim, 4),
                            payload=payload,
                            cache_key=str(row["cache_key"]),
                        )
                    return CacheLookupResult(
                        hit=False,
                        status="MISS",
                        similarity=round(sim, 4),
                    )

                # PostgreSQL JSONB fallback or SQLite mode
                if self._db.backend == "postgresql":
                    rows = self._db.execute_fetchall(
                        conn,
                        """
                        SELECT cache_key, embedding_json, payload_json
                        FROM semantic_cache
                        WHERE tenant_id = %s
                          AND user_id = %s
                          AND expires_at > %s
                          AND embedding_dim = %s
                        """,
                        (tenant_id, user_id, now_dt, vec_dim),
                    )
                else:
                    rows = self._db.execute_fetchall(
                        conn,
                        """
                        SELECT cache_key, embedding_json, payload_json
                        FROM semantic_cache
                        WHERE tenant_id = %s
                          AND user_id = %s
                          AND expires_at_epoch > %s
                          AND embedding_dim = %s
                        """,
                        (tenant_id, user_id, now_epoch, vec_dim),
                    )

            best_sim = -1.0
            best_payload: dict[str, Any] | None = None
            best_key: str | None = None
            for r in rows:
                raw_emb = r["embedding_json"]
                emb_list = json.loads(raw_emb) if isinstance(raw_emb, str) else list(raw_emb)
                sim = self._cosine(q_vec, emb_list)
                if sim > best_sim:
                    best_sim = sim
                    raw_p = r["payload_json"]
                    best_payload = json.loads(raw_p) if isinstance(raw_p, str) else dict(raw_p)
                    best_key = str(r["cache_key"])

            if best_payload is not None and best_sim >= self.threshold:
                return CacheLookupResult(
                    hit=True,
                    status="HIT",
                    similarity=round(best_sim, 4),
                    payload=best_payload,
                    cache_key=best_key,
                )
            return CacheLookupResult(
                hit=False,
                status="MISS",
                similarity=round(best_sim, 4) if best_sim >= 0 else None,
            )
        except Exception as exc:
            logger.warning(
                "Database semantic cache lookup failed (%s); treating as cache miss.",
                type(exc).__name__,
                extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
            )
            return CacheLookupResult(hit=False, status="MISS")

    def _lookup_memory(self, tenant_id: str, user_id: str, q_vec: list[float]) -> CacheLookupResult:
        now = time.time()
        expired_keys = [k for k, e in self._mem_entries.items() if e.expires_at <= now]
        for k in expired_keys:
            self._delete_memory_key(k)

        best_sim = -1.0
        best_entry: CacheEntry | None = None
        for entry in self._mem_entries.values():
            if entry.tenant_id != tenant_id or entry.user_id != user_id:
                continue
            sim = self._cosine(q_vec, entry.vector)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.threshold:
            return CacheLookupResult(
                hit=True,
                status="HIT",
                similarity=round(best_sim, 4),
                payload=dict(best_entry.payload),
                cache_key=best_entry.cache_key,
            )
        return CacheLookupResult(
            hit=False,
            status="MISS",
            similarity=round(best_sim, 4) if best_sim >= 0 else None,
        )

    def _lookup_redisearch(
        self, tenant_id: str, user_id: str, q_vec: list[float]
    ) -> CacheLookupResult:
        try:
            vec_bytes = np.asarray(q_vec, dtype=np.float32).tobytes()
            t_tag = self._escape_tag(tenant_id)
            u_tag = self._escape_tag(user_id)
            query = f"(@tenant_id:{{{t_tag}}} @user_id:{{{u_tag}}})=>[KNN 1 @embedding $vec AS dist]"
            res = self._redis.execute_command(
                "FT.SEARCH",
                self.INDEX_NAME,
                query,
                "PARAMS",
                "2",
                "vec",
                vec_bytes,
                "SORTBY",
                "dist",
                "RETURN",
                "2",
                "dist",
                "payload",
                "DIALECT",
                "2",
            )
            if not res or int(res[0]) == 0:
                return CacheLookupResult(hit=False, status="MISS")
            key_bytes = res[1]
            fields_list = res[2]
            fields = {
                fields_list[i].decode("utf-8"): fields_list[i + 1]
                for i in range(0, len(fields_list), 2)
            }
            cosine_dist = float(fields.get("dist", b"1.0"))
            similarity = max(0.0, 1.0 - cosine_dist)
            if similarity >= self.threshold and "payload" in fields:
                payload = json.loads(fields["payload"].decode("utf-8"))
                return CacheLookupResult(
                    hit=True,
                    status="HIT",
                    similarity=round(similarity, 4),
                    payload=payload,
                    cache_key=key_bytes.decode("utf-8"),
                )
            return CacheLookupResult(hit=False, status="MISS", similarity=round(similarity, 4))
        except Exception as exc:
            logger.warning(
                "RediSearch lookup failed (%s); treating as cache miss.",
                type(exc).__name__,
                extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
            )
            return CacheLookupResult(hit=False, status="MISS")

    def _lookup_redis_hash(
        self, tenant_id: str, user_id: str, q_vec: list[float]
    ) -> CacheLookupResult:
        try:
            prefix = f"rw:sc:{tenant_id}:{user_id}:*"
            best_sim = -1.0
            best_payload: dict[str, Any] | None = None
            best_key: str | None = None
            for key in self._redis.scan_iter(match=prefix, count=100):
                raw = self._redis.hgetall(key)
                if not raw or b"embedding" not in raw or b"payload" not in raw:
                    continue
                vec = np.frombuffer(raw[b"embedding"], dtype=np.float32).tolist()
                sim = self._cosine(q_vec, vec)
                if sim > best_sim:
                    best_sim = sim
                    best_payload = json.loads(raw[b"payload"].decode("utf-8"))
                    best_key = key.decode("utf-8")
            if best_payload is not None and best_sim >= self.threshold:
                return CacheLookupResult(
                    hit=True,
                    status="HIT",
                    similarity=round(best_sim, 4),
                    payload=best_payload,
                    cache_key=best_key,
                )
            return CacheLookupResult(
                hit=False,
                status="MISS",
                similarity=round(best_sim, 4) if best_sim >= 0 else None,
            )
        except Exception as exc:
            logger.warning(
                "Redis hash lookup failed (%s); treating as cache miss.",
                type(exc).__name__,
                extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
            )
            return CacheLookupResult(hit=False, status="MISS")

    def store(
        self,
        tenant_id: str,
        user_id: str,
        question: str,
        payload: dict[str, Any],
        shipment_ids: list[str] | None = None,
        document_ids: list[str] | None = None,
        ttl_seconds: float | None = None,
    ) -> str | None:
        """Store a cacheable response scoped strictly to `(tenant_id, user_id)`."""
        if not self.enabled:
            return None
        effective_ttl = float(self.ttl) if ttl_seconds is None else float(ttl_seconds)
        if effective_ttl <= 0:
            return None

        q_vec = self.embedder.embed_query(question)
        cache_key = f"rw:sc:{tenant_id}:{user_id}:{uuid.uuid4().hex[:12]}"
        norm_shipments = sorted({s.strip().upper() for s in (shipment_ids or []) if s and s.strip()})
        norm_docs = sorted({d.strip() for d in (document_ids or []) if d and d.strip()})
        now_epoch = time.time()
        exp_epoch = now_epoch + effective_ttl
        now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
        exp_dt = datetime.fromtimestamp(exp_epoch, tz=timezone.utc)
        answer_text = str(payload.get("answer") or "")

        if self._db is not None:
            try:
                payload_str = json.dumps(payload)
                emb_str = json.dumps(q_vec)
                vec_dim = len(q_vec)
                with self._db.write_connection() as conn:
                    if self._use_pgvector(vec_dim):
                        vec_literal = self._format_pgvector(q_vec)
                        self._db.execute_write(
                            conn,
                            """
                            INSERT INTO semantic_cache (
                                cache_key, tenant_id, user_id, question, answer,
                                payload_json, embedding_json, embedding_dim, embedding,
                                shipment_ids, document_ids, created_at, expires_at
                            ) VALUES (
                                %s, %s, %s, %s, %s,
                                %s::jsonb, %s::jsonb, %s, %s::vector,
                                %s, %s, %s, %s
                            )
                            """,
                            (
                                cache_key,
                                tenant_id,
                                user_id,
                                question,
                                answer_text,
                                payload_str,
                                emb_str,
                                vec_dim,
                                vec_literal,
                                norm_shipments,
                                norm_docs,
                                now_dt,
                                exp_dt,
                            ),
                        )
                    elif self._db.backend == "postgresql":
                        self._db.execute_write(
                            conn,
                            """
                            INSERT INTO semantic_cache (
                                cache_key, tenant_id, user_id, question, answer,
                                payload_json, embedding_json, embedding_dim,
                                shipment_ids, document_ids, created_at, expires_at
                            ) VALUES (
                                %s, %s, %s, %s, %s,
                                %s::jsonb, %s::jsonb, %s,
                                %s, %s, %s, %s
                            )
                            """,
                            (
                                cache_key,
                                tenant_id,
                                user_id,
                                question,
                                answer_text,
                                payload_str,
                                emb_str,
                                vec_dim,
                                norm_shipments,
                                norm_docs,
                                now_dt,
                                exp_dt,
                            ),
                        )
                    else:
                        self._db.execute_write(
                            conn,
                            """
                            INSERT INTO semantic_cache (
                                cache_key, tenant_id, user_id, question, answer,
                                payload_json, embedding_json, embedding_dim,
                                shipment_ids, document_ids,
                                created_at, expires_at, expires_at_epoch
                            ) VALUES (
                                %s, %s, %s, %s, %s,
                                %s, %s, %s,
                                %s, %s,
                                %s, %s, %s
                            )
                            """,
                            (
                                cache_key,
                                tenant_id,
                                user_id,
                                question,
                                answer_text,
                                payload_str,
                                emb_str,
                                vec_dim,
                                json.dumps(norm_shipments),
                                json.dumps(norm_docs),
                                now_dt.isoformat(),
                                exp_dt.isoformat(),
                                exp_epoch,
                            ),
                        )
                    conn.commit()
                self._maybe_cleanup_expired()
                return cache_key
            except Exception as exc:
                logger.warning(
                    "Database semantic cache store failed (%s); skipping cache write.",
                    type(exc).__name__,
                    extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
                )
                return None

        if self._redis is not None:
            try:
                ttl_int = max(1, int(round(effective_ttl)))
                vec_bytes = np.asarray(q_vec, dtype=np.float32).tobytes()
                pipe = self._redis.pipeline()
                pipe.hset(
                    cache_key,
                    mapping={
                        "tenant_id": tenant_id,
                        "user_id": user_id,
                        "question": question,
                        "embedding": vec_bytes,
                        "payload": json.dumps(payload),
                    },
                )
                pipe.expire(cache_key, ttl_int)
                for shp_id in norm_shipments:
                    idx_key = f"rw:shp_idx:{tenant_id}:{shp_id}"
                    pipe.sadd(idx_key, cache_key)
                    pipe.expire(idx_key, ttl_int + 60)
                for doc_id in norm_docs:
                    d_key = f"rw:doc_idx:{doc_id}"
                    pipe.sadd(d_key, cache_key)
                    pipe.expire(d_key, ttl_int + 60)
                pipe.execute()
                return cache_key
            except Exception as exc:
                logger.warning(
                    "Redis store failed (%s); skipping cache write.",
                    type(exc).__name__,
                    extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
                )
                return None

        entry = CacheEntry(
            cache_key=cache_key,
            tenant_id=tenant_id,
            user_id=user_id,
            question=question,
            vector=q_vec,
            payload=dict(payload),
            shipment_ids=norm_shipments,
            document_ids=norm_docs,
            created_at=now_epoch,
            expires_at=exp_epoch,
        )
        self._mem_entries[cache_key] = entry
        for shp_id in norm_shipments:
            self._mem_shipment_idx.setdefault((tenant_id, shp_id), set()).add(cache_key)
        for doc_id in norm_docs:
            self._mem_doc_idx.setdefault(doc_id, set()).add(cache_key)
        return cache_key

    def _delete_memory_key(self, cache_key: str) -> None:
        entry = self._mem_entries.pop(cache_key, None)
        if not entry:
            return
        for shp_id in entry.shipment_ids:
            bucket = self._mem_shipment_idx.get((entry.tenant_id, shp_id))
            if bucket:
                bucket.discard(cache_key)
                if not bucket:
                    self._mem_shipment_idx.pop((entry.tenant_id, shp_id), None)
        for doc_id in entry.document_ids:
            dbucket = self._mem_doc_idx.get(doc_id)
            if dbucket:
                dbucket.discard(cache_key)
                if not dbucket:
                    self._mem_doc_idx.pop(doc_id, None)

    def invalidate_by_shipment(self, tenant_id: str, shipment_id: str) -> int:
        """Invalidate cached answers referencing `(tenant_id, shipment_id)` or tenant-wide shipment lists."""
        shp_upper = shipment_id.strip().upper()

        if self._db is not None:
            try:
                with self._db.write_connection() as conn:
                    if self._db.backend == "postgresql":
                        deleted = self._db.execute_write(
                            conn,
                            """
                            DELETE FROM semantic_cache
                            WHERE tenant_id = %s
                              AND (%s = ANY(shipment_ids) OR %s = ANY(shipment_ids))
                            """,
                            (tenant_id, shp_upper, ALL_SHIPMENTS_TAG),
                        )
                    else:
                        deleted = self._db.execute_write(
                            conn,
                            """
                            DELETE FROM semantic_cache
                            WHERE tenant_id = %s
                              AND EXISTS (
                                  SELECT 1 FROM json_each(semantic_cache.shipment_ids)
                                  WHERE value IN (%s, %s)
                              )
                            """,
                            (tenant_id, shp_upper, ALL_SHIPMENTS_TAG),
                        )
                    conn.commit()
                logger.info(
                    "Invalidated %d database cached entries for tenant=%s shipment=%s",
                    deleted,
                    tenant_id,
                    shp_upper,
                    extra={"event": "semantic_cache_invalidated", "tenant_id": tenant_id},
                )
                return deleted
            except Exception as exc:
                logger.warning(
                    "Database shipment cache invalidation failed (%s).",
                    type(exc).__name__,
                    extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
                )
                return 0

        if self._redis is not None:
            try:
                idx_keys = [
                    f"rw:shp_idx:{tenant_id}:{shp_upper}",
                    f"rw:shp_idx:{tenant_id}:{ALL_SHIPMENTS_TAG}",
                ]
                keys_set: set[Any] = set()
                for ik in idx_keys:
                    keys_set.update(self._redis.smembers(ik))
                deleted = 0
                if keys_set:
                    deleted = int(self._redis.delete(*list(keys_set)))
                self._redis.delete(*idx_keys)
                logger.info(
                    "Invalidated %d cached entries for tenant=%s shipment=%s",
                    deleted,
                    tenant_id,
                    shp_upper,
                )
                return deleted
            except Exception as exc:
                logger.warning(
                    "Redis shipment invalidation failed (%s).",
                    type(exc).__name__,
                    extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
                )
                return 0

        keys = set(self._mem_shipment_idx.get((tenant_id, shp_upper), set())) | set(
            self._mem_shipment_idx.get((tenant_id, ALL_SHIPMENTS_TAG), set())
        )
        for k in list(keys):
            self._delete_memory_key(k)
        logger.info(
            "Invalidated %d in-memory cached entries for tenant=%s shipment=%s",
            len(keys),
            tenant_id,
            shp_upper,
        )
        return len(keys)

    def invalidate_by_documents(
        self,
        document_ids: list[str] | None = None,
        invalidate_all_compliance: bool = False,
    ) -> int:
        """Invalidate cached compliance answers referencing modified/added/removed documents."""
        targets = sorted(
            {d.strip() for d in (document_ids or []) if d and d.strip()} | {ALL_COMPLIANCE_DOCS_TAG}
        )
        if not invalidate_all_compliance and not (document_ids or []):
            return 0

        if self._db is not None:
            try:
                with self._db.write_connection() as conn:
                    if self._db.backend == "postgresql":
                        if invalidate_all_compliance:
                            deleted = self._db.execute_write(
                                conn,
                                "DELETE FROM semantic_cache WHERE cardinality(document_ids) > 0",
                            )
                        else:
                            deleted = self._db.execute_write(
                                conn,
                                "DELETE FROM semantic_cache WHERE document_ids && %s::text[]",
                                (targets,),
                            )
                    else:
                        if invalidate_all_compliance:
                            deleted = self._db.execute_write(
                                conn,
                                "DELETE FROM semantic_cache WHERE json_array_length(document_ids) > 0",
                            )
                        else:
                            placeholders = ", ".join(["%s"] * len(targets))
                            deleted = self._db.execute_write(
                                conn,
                                f"""
                                DELETE FROM semantic_cache
                                WHERE EXISTS (
                                    SELECT 1 FROM json_each(semantic_cache.document_ids)
                                    WHERE value IN ({placeholders})
                                )
                                """,
                                tuple(targets),
                            )
                    conn.commit()
                logger.info(
                    "Invalidated %d database cached entries for compliance documents=%s",
                    deleted,
                    "ALL" if invalidate_all_compliance else document_ids,
                    extra={"event": "semantic_cache_doc_invalidated"},
                )
                return deleted
            except Exception as exc:
                logger.warning(
                    "Database compliance cache invalidation failed (%s).",
                    type(exc).__name__,
                    extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
                )
                return 0

        if self._redis is not None:
            try:
                idx_keys = [f"rw:doc_idx:{d}" for d in targets]
                keys_set: set[Any] = set()
                for ik in idx_keys:
                    keys_set.update(self._redis.smembers(ik))
                deleted = int(self._redis.delete(*list(keys_set))) if keys_set else 0
                if idx_keys:
                    self._redis.delete(*idx_keys)
                return deleted
            except Exception as exc:
                logger.warning(
                    "Redis document invalidation failed (%s).",
                    type(exc).__name__,
                    extra={"event": "cache_backend_error", "error_type": type(exc).__name__},
                )
                return 0

        if invalidate_all_compliance:
            keys = {k for k, e in self._mem_entries.items() if e.document_ids}
        else:
            keys = set()
            for d in targets:
                keys.update(self._mem_doc_idx.get(d, set()))
        for k in list(keys):
            self._delete_memory_key(k)
        return len(keys)

    def health_check(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, "Disabled via SEMANTIC_CACHE_ENABLED=false"
        ttl_days = round(self.ttl / 86400.0, 1)
        if self._db is not None:
            try:
                now_epoch = time.time()
                now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
                with self._db.write_connection() as conn:
                    if self._db.backend == "postgresql":
                        row = self._db.execute_fetchone(
                            conn,
                            "SELECT COUNT(*) AS cnt FROM semantic_cache WHERE expires_at > %s",
                            (now_dt,),
                        )
                    else:
                        row = self._db.execute_fetchone(
                            conn,
                            "SELECT COUNT(*) AS cnt FROM semantic_cache WHERE expires_at_epoch > %s",
                            (now_epoch,),
                        )
                cnt = int(row["cnt"]) if row else 0
                pgv_note = (
                    f", pgvector={self._db.pgvector_version}"
                    if (self._db.backend == "postgresql" and self._db.pgvector_enabled)
                    else ""
                )
                return (
                    True,
                    f"Connected ({self.backend_name}{pgv_note}), active_entries={cnt}, "
                    f"threshold={self.threshold}, ttl={int(self.ttl)}s ({ttl_days}d)",
                )
            except Exception as exc:
                return False, f"Database cache error: {type(exc).__name__}"
        if self._redis is not None:
            try:
                self._redis.ping()
                return (
                    True,
                    f"Connected ({self.backend_name}), threshold={self.threshold}, "
                    f"ttl={int(self.ttl)}s ({ttl_days}d)",
                )
            except Exception as exc:
                return False, f"Redis error: {type(exc).__name__}"
        return (
            True,
            f"Active ({self.backend_name}), entries={len(self._mem_entries)}, "
            f"threshold={self.threshold}, ttl={int(self.ttl)}s ({ttl_days}d)",
        )
