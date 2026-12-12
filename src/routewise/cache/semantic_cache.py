"""Tenant- and user-isolated Semantic Cache with shipment-ID invalidation.

How vector similarity search works across backends:
1. Redis Stack (`redis/redis-stack-server` in `docker-compose.yml`):
   - Bundles the RediSearch module (`FT.CREATE`, `FT.SEARCH`), which performs native
     vector KNN similarity search inside Redis over HNSW/FLAT FLOAT32 vectors,
     pre-filtered by `@tenant_id` and `@user_id` tags so cross-tenant hits are impossible.
2. Plain Redis (if a user runs standard `redis:7` without RediSearch):
   - Automatically detects that `FT._LIST` is unavailable and falls back to storing
     JSON+vector blobs in Redis Hashes under `rw:cache:{tenant}:{user}:*` with TTL,
     computing cosine similarity in Python (NumPy).
3. In-memory fallback (`CACHE_BACKEND=memory` or Redis unreachable):
   - Identical isolation, threshold, TTL, follow-up bypass, and shipment invalidation
     semantics for zero-Docker local runs and CI tests.

Cache invalidation & future production extension:
- Implemented here: Explicit event-driven invalidation by `(tenant_id, shipment_id)`
  via a reverse index (`shipment_id -> cache keys`) and API endpoint
  `POST /api/v1/shipments/{shipment_id}/invalidate-cache`.
- Future production extension (NOT implemented): PostgreSQL logical replication +
  Debezium CDC streaming `shipments` row updates into Kafka/Redis Streams to invoke
  `invalidate_by_shipment()` automatically whenever shipment status/ETA changes.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.rag.embeddings import BaseEmbedder

logger = get_logger("routewise.cache.semantic_cache")

_SHIPMENT_ID_RE = re.compile(r"\bSHP-\d{4}-\d{4}\b", re.IGNORECASE)
_FOLLOWUP_PATTERNS = re.compile(
    r"\b(it|its|that|this|those|them|there|same|above|previous|also|and\s+what\s+about|"
    r"what\s+about\s+the\s+(weather|customs|risk|compliance)|how\s+about)\b",
    re.IGNORECASE,
)


def is_context_dependent_followup(question: str, has_prior_turns: bool) -> bool:
    """Detect follow-up prompts that depend on earlier conversation turns.

    To avoid unsafe or misleading semantic cache hits (e.g., "What about its weather?"
    matching a different shipment from an earlier conversation), we bypass semantic
    caching whenever prior turns exist and the query relies on anaphora/ellipsis
    without naming a self-contained shipment ID.
    """
    if not has_prior_turns:
        return False
    stripped = question.strip()
    has_explicit_shipment = bool(_SHIPMENT_ID_RE.search(stripped))
    if has_explicit_shipment:
        return False
    if _FOLLOWUP_PATTERNS.search(stripped):
        return True
    # Very short questions in an ongoing thread (e.g. "Weather?", "Any holds?") are usually contextual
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
    expires_at: float = 0.0


@dataclass
class CacheLookupResult:
    hit: bool
    status: str  # HIT | MISS | BYPASS_CONTEXTUAL | BYPASS_REQUESTED | DISABLED
    similarity: float | None = None
    payload: dict[str, Any] | None = None
    cache_key: str | None = None


class SemanticCache:
    """Unified semantic cache supporting Redis Stack (RediSearch), plain Redis, and in-memory."""

    INDEX_NAME = "idx:routewise_semcache"

    def __init__(self, embedder: BaseEmbedder, settings: Settings) -> None:
        self.embedder = embedder
        self.settings = settings
        self.enabled = settings.semantic_cache_enabled
        self.threshold = settings.semantic_cache_threshold
        self.ttl = settings.semantic_cache_ttl_seconds
        self.backend_name = "memory"
        self._redis = None
        self._redisearch_available = False

        # In-memory store (used when CACHE_BACKEND=memory or Redis unavailable)
        self._mem_entries: dict[str, CacheEntry] = {}
        self._mem_shipment_idx: dict[tuple[str, str], set[str]] = {}

        if settings.cache_backend == "redis":
            self._init_redis(settings.redis_url)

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

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom < 1e-12:
            return 0.0
        return float(np.dot(va, vb) / denom)

    @staticmethod
    def _escape_tag(val: str) -> str:
        return re.sub(r"([^A-Za-z0-9_])", r"\\\1", val)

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

        q_vec = self.embedder.embed_query(question)

        if self._redis is not None:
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

    def _lookup_memory(self, tenant_id: str, user_id: str, q_vec: list[float]) -> CacheLookupResult:
        now = time.time()
        expired_keys = [k for k, e in self._mem_entries.items() if e.expires_at <= now]
        for k in expired_keys:
            self._delete_memory_key(k)

        best_sim = -1.0
        best_entry: CacheEntry | None = None
        for entry in self._mem_entries.values():
            # STRICT tenant + user isolation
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
            # res format: [total_count, key1, [field1, val1, ...]]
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
            logger.warning("RediSearch lookup failed (%s); treating as cache miss.", exc)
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
            logger.warning("Redis hash lookup failed (%s); treating as cache miss.", exc)
            return CacheLookupResult(hit=False, status="MISS")

    def store(
        self,
        tenant_id: str,
        user_id: str,
        question: str,
        payload: dict[str, Any],
        shipment_ids: list[str] | None = None,
    ) -> str | None:
        """Store a cacheable response scoped strictly to `(tenant_id, user_id)`."""
        if not self.enabled:
            return None

        q_vec = self.embedder.embed_query(question)
        cache_key = f"rw:sc:{tenant_id}:{user_id}:{uuid.uuid4().hex[:12]}"
        norm_shipments = sorted({s.upper() for s in (shipment_ids or [])})

        if self._redis is not None:
            try:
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
                pipe.expire(cache_key, self.ttl)
                for shp_id in norm_shipments:
                    idx_key = f"rw:shp_idx:{tenant_id}:{shp_id}"
                    pipe.sadd(idx_key, cache_key)
                    pipe.expire(idx_key, self.ttl + 60)
                pipe.execute()
                return cache_key
            except Exception as exc:
                logger.warning("Redis store failed (%s); skipping cache write.", exc)
                return None

        entry = CacheEntry(
            cache_key=cache_key,
            tenant_id=tenant_id,
            user_id=user_id,
            question=question,
            vector=q_vec,
            payload=dict(payload),
            shipment_ids=norm_shipments,
            expires_at=time.time() + self.ttl,
        )
        self._mem_entries[cache_key] = entry
        for shp_id in norm_shipments:
            self._mem_shipment_idx.setdefault((tenant_id, shp_id), set()).add(cache_key)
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

    def invalidate_by_shipment(self, tenant_id: str, shipment_id: str) -> int:
        """Invalidate all cached answers referencing `(tenant_id, shipment_id)`."""
        shp_upper = shipment_id.strip().upper()
        if self._redis is not None:
            try:
                idx_key = f"rw:shp_idx:{tenant_id}:{shp_upper}"
                keys = list(self._redis.smembers(idx_key))
                deleted = 0
                if keys:
                    deleted = int(self._redis.delete(*keys))
                self._redis.delete(idx_key)
                logger.info(
                    "Invalidated %d cached entries for tenant=%s shipment=%s",
                    deleted,
                    tenant_id,
                    shp_upper,
                )
                return deleted
            except Exception as exc:
                logger.warning("Redis shipment invalidation failed: %s", exc)
                return 0

        keys = list(self._mem_shipment_idx.pop((tenant_id, shp_upper), set()))
        for k in keys:
            self._mem_entries.pop(k, None)
        logger.info(
            "Invalidated %d in-memory cached entries for tenant=%s shipment=%s",
            len(keys),
            tenant_id,
            shp_upper,
        )
        return len(keys)

    def health_check(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, "Disabled via SEMANTIC_CACHE_ENABLED=false"
        if self._redis is not None:
            try:
                self._redis.ping()
                return True, f"Connected ({self.backend_name}), threshold={self.threshold}, ttl={self.ttl}s"
            except Exception as exc:
                return False, f"Redis error: {type(exc).__name__}"
        return (
            True,
            f"Active ({self.backend_name}), entries={len(self._mem_entries)}, "
            f"threshold={self.threshold}, ttl={self.ttl}s",
        )
