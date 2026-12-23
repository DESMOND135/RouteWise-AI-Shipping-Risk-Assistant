"""Hybrid vector + lexical document stores backed by PostgreSQL (pgvector + tsvector) or local JSON.

Two backends share the `DocumentStore` interface and support metadata filtering:
1. `PostgresHybridVectorStore` (`VECTOR_STORE_BACKEND=database` or `postgresql`, default):
   - Stores compliance chunks and 384-d embeddings in the `compliance_chunks` table inside
     the primary PostgreSQL (Neon) or SQLite database — eliminating the need for a separate
     Weaviate server.
   - On PostgreSQL with `pgvector` enabled (Neon): combines native `pgvector` cosine
     similarity (`1.0 - (embedding <=> query_vec::vector)`) with PostgreSQL full-text
     `ts_rank_cd(text_search, plainto_tsquery('english', query))` and SQL metadata filtering
     (`document_name`, `page_number`, or `metadata_json` key/value pairs).
   - On SQLite (or PostgreSQL without `pgvector`): scores filtered rows with NumPy cosine
     similarity + Okapi BM25 lexical scoring.
2. `LocalHybridVectorStore` (`VECTOR_STORE_BACKEND=local`):
   - Lightweight JSON-persisted hybrid store (NumPy cosine + Okapi BM25 + metadata filtering)
     for isolated zero-DB unit tests.
"""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from routewise.config import Settings
from routewise.observability.logging_config import get_logger

if TYPE_CHECKING:
    from routewise.storage.database import DatabaseManager

logger = get_logger("routewise.rag.vector_store")

_WORD_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


@dataclass
class DocumentChunk:
    chunk_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: DocumentChunk
    dense_score: float
    lexical_score: float
    hybrid_score: float
    rerank_score: float = 0.0


def _matches_metadata_filter(chunk: DocumentChunk, metadata_filter: dict[str, Any] | None) -> bool:
    """Evaluate optional metadata filters (`document_name`, `page_number`, or custom metadata keys)."""
    if not metadata_filter:
        return True
    for key, expected in metadata_filter.items():
        if expected is None:
            continue
        if key == "document_name":
            if str(expected).lower() not in chunk.document_name.lower():
                return False
        elif key == "page_number":
            if int(chunk.page_number) != int(expected):
                return False
        else:
            actual = (chunk.metadata or {}).get(key)
            if actual is None or str(actual).lower() != str(expected).lower():
                return False
    return True


def _bm25_scores_for_texts(query_text: str, texts: list[str]) -> np.ndarray:
    n_docs = len(texts)
    if n_docs == 0:
        return np.zeros(0, dtype=np.float32)
    q_tokens = _WORD_RE.findall((query_text or "").lower())
    if not q_tokens:
        return np.zeros(n_docs, dtype=np.float32)

    doc_tokens = [_WORD_RE.findall(t.lower()) for t in texts]
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1
    avgdl = sum(len(t) for t in doc_tokens) / max(n_docs, 1)

    k1 = 1.5
    b = 0.75
    scores = np.zeros(n_docs, dtype=np.float32)
    for i, toks in enumerate(doc_tokens):
        if not toks:
            continue
        tf = Counter(toks)
        dl = len(toks)
        s = 0.0
        for qt in q_tokens:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            df_t = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            s += idf * (freq * (k1 + 1.0)) / denom
        scores[i] = s
    return scores


class DocumentStore(ABC):
    backend_name: str

    @abstractmethod
    def clear_and_upsert(self, chunks: list[DocumentChunk]) -> int:
        """Replace indexed compliance chunks cleanly."""

    @abstractmethod
    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
        alpha: float = 0.55,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Run hybrid (dense + lexical) search with optional metadata filtering."""

    @abstractmethod
    def count(self) -> int:
        """Return number of indexed chunks."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Check store readiness."""


class LocalHybridVectorStore(DocumentStore):
    """Lightweight local JSON-persisted store implementing cosine + Okapi BM25 hybrid search."""

    backend_name = "local_hybrid"

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._chunks: list[DocumentChunk] = []
        self._matrix: np.ndarray | None = None
        self._load_if_exists()

    def _rebuild_memory_structures(self) -> None:
        if self._chunks:
            mat = np.asarray([c.vector for c in self._chunks], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            self._matrix = mat / norms
        else:
            self._matrix = None

    def _load_if_exists(self) -> None:
        if not self.index_path.exists():
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._chunks = [DocumentChunk(**item) for item in raw.get("chunks", [])]
            self._rebuild_memory_structures()
        except Exception as exc:
            logger.warning("Failed to load local vector index (%s); starting empty.", exc)
            self._chunks = []

    def clear_and_upsert(self, chunks: list[DocumentChunk]) -> int:
        self._chunks = list(chunks)
        self._rebuild_memory_structures()
        payload = {"chunks": [asdict(c) for c in self._chunks]}
        self.index_path.write_text(json.dumps(payload), encoding="utf-8")
        logger.info("Indexed %d chunks into LocalHybridVectorStore (%s)", len(chunks), self.index_path)
        return len(chunks)

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
        alpha: float = 0.55,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        if not self._chunks or self._matrix is None:
            return []

        eligible_indices = [
            i for i, ch in enumerate(self._chunks) if _matches_metadata_filter(ch, metadata_filter)
        ]
        if not eligible_indices:
            return []

        q_vec = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12:
            q_vec /= q_norm

        sub_mat = self._matrix[eligible_indices]
        dense_raw = np.clip(sub_mat @ q_vec, 0.0, 1.0)
        bm25_raw = _bm25_scores_for_texts(query_text, [self._chunks[i].text for i in eligible_indices])
        bm25_norm = bm25_raw / (bm25_raw + 3.0) if np.max(bm25_raw) > 0 else bm25_raw

        hybrid = alpha * dense_raw + (1.0 - alpha) * bm25_norm
        order = np.argsort(-hybrid)[:top_k]

        hits: list[SearchHit] = []
        for pos in order:
            p = int(pos)
            orig_idx = eligible_indices[p]
            hits.append(
                SearchHit(
                    chunk=self._chunks[orig_idx],
                    dense_score=float(dense_raw[p]),
                    lexical_score=float(bm25_norm[p]),
                    hybrid_score=float(hybrid[p]),
                    rerank_score=float(hybrid[p]),
                )
            )
        return hits

    def count(self) -> int:
        return len(self._chunks)

    def health_check(self) -> tuple[bool, str]:
        return True, f"Ready (local_hybrid), chunks_indexed={len(self._chunks)}"


class PostgresHybridVectorStore(DocumentStore):
    """Database-backed hybrid store using PostgreSQL `pgvector` + `tsvector` (or SQLite fallback)."""

    PGVECTOR_FIXED_DIM = 384

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        if db.backend == "postgresql" and db.pgvector_enabled:
            self.backend_name = "postgresql_pgvector_hybrid"
        elif db.backend == "postgresql":
            self.backend_name = "postgresql_hybrid"
        else:
            self.backend_name = "sqlite_hybrid"

    @staticmethod
    def _format_pgvector(vec: list[float]) -> str:
        return "[" + ",".join(f"{float(v):.7f}" for v in vec) + "]"

    @staticmethod
    def _build_or_tsquery(query_text: str) -> str:
        """Build a safe PostgreSQL OR tsquery so natural-language questions match relevant chunks."""
        stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "what", "which",
            "when", "where", "how", "does", "are", "can", "could", "should", "would",
            "you", "our", "your", "about", "into", "under", "have", "has", "been",
            "please", "tell", "give", "show", "need", "required", "apply", "any",
        }
        tokens: list[str] = []
        seen: set[str] = set()
        for tok in re.findall(r"[a-z0-9]+", (query_text or "").lower()):
            if len(tok) < 2 or tok in stopwords or tok in seen:
                continue
            seen.add(tok)
            tokens.append(tok)
            if len(tokens) >= 16:
                break
        if not tokens:
            tokens = [t for t in re.findall(r"[a-z0-9]+", (query_text or "").lower()) if len(t) >= 2][:8]
        return " | ".join(tokens)

    def _use_pgvector(self, vec_dim: int) -> bool:
        return bool(
            self.db.backend == "postgresql"
            and self.db.pgvector_enabled
            and vec_dim == self.PGVECTOR_FIXED_DIM
        )

    def clear_and_upsert(self, chunks: list[DocumentChunk]) -> int:
        with self.db.write_connection() as conn:
            self.db.execute_write(conn, "DELETE FROM compliance_chunks")
            for c in chunks:
                meta_str = json.dumps(c.metadata or {})
                emb_str = json.dumps(c.vector)
                vec_dim = len(c.vector)
                if self._use_pgvector(vec_dim):
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO compliance_chunks (
                            chunk_id, document_name, page_number, chunk_index,
                            text, metadata_json, embedding_json, embedding_dim, embedding
                        ) VALUES (
                            %s, %s, %s, %s,
                            %s, %s::jsonb, %s::jsonb, %s, %s::vector
                        )
                        """,
                        (
                            c.chunk_id,
                            c.document_name,
                            int(c.page_number),
                            int(c.chunk_index),
                            c.text,
                            meta_str,
                            emb_str,
                            vec_dim,
                            self._format_pgvector(c.vector),
                        ),
                    )
                elif self.db.backend == "postgresql":
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO compliance_chunks (
                            chunk_id, document_name, page_number, chunk_index,
                            text, metadata_json, embedding_json, embedding_dim
                        ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                        """,
                        (
                            c.chunk_id,
                            c.document_name,
                            int(c.page_number),
                            int(c.chunk_index),
                            c.text,
                            meta_str,
                            emb_str,
                            vec_dim,
                        ),
                    )
                else:
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO compliance_chunks (
                            chunk_id, document_name, page_number, chunk_index,
                            text, metadata_json, embedding_json, embedding_dim
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            c.chunk_id,
                            c.document_name,
                            int(c.page_number),
                            int(c.chunk_index),
                            c.text,
                            meta_str,
                            emb_str,
                            vec_dim,
                        ),
                    )
            conn.commit()
        logger.info("Indexed %d chunks into %s (`compliance_chunks`).", len(chunks), self.backend_name)
        return len(chunks)

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
        alpha: float = 0.55,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        vec_dim = len(query_vector)
        if self._use_pgvector(vec_dim):
            return self._hybrid_search_pgvector(query_text, query_vector, top_k, alpha, metadata_filter)
        return self._hybrid_search_generic(query_text, query_vector, top_k, alpha, metadata_filter)

    def _hybrid_search_pgvector(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int,
        alpha: float,
        metadata_filter: dict[str, Any] | None,
    ) -> list[SearchHit]:
        vec_str = self._format_pgvector(query_vector)
        clauses = ["embedding IS NOT NULL", "embedding_dim = %s"]
        filter_params: list[Any] = [len(query_vector)]

        if metadata_filter:
            if metadata_filter.get("document_name"):
                clauses.append("LOWER(document_name) LIKE %s")
                filter_params.append(f"%{str(metadata_filter['document_name']).lower()}%")
            if metadata_filter.get("page_number") is not None:
                clauses.append("page_number = %s")
                filter_params.append(int(metadata_filter["page_number"]))
            for k, v in metadata_filter.items():
                if k in ("document_name", "page_number") or v is None:
                    continue
                clauses.append("LOWER(COALESCE(metadata_json ->> %s, '')) = LOWER(%s)")
                filter_params.extend([str(k), str(v)])

        or_tsquery = self._build_or_tsquery(query_text)
        tsq_expr = "to_tsquery('english', %s)" if or_tsquery else "plainto_tsquery('english', %s)"
        tsq_param = or_tsquery or query_text

        where_sql = " AND ".join(clauses)
        sql = f"""
        SELECT
            chunk_id, document_name, page_number, chunk_index, text, metadata_json,
            GREATEST(0.0, LEAST(1.0, 1.0 - (embedding <=> %s::vector))) AS dense_score,
            ts_rank_cd(text_search, {tsq_expr}) AS fts_raw
        FROM compliance_chunks
        WHERE {where_sql}
        ORDER BY (
            %s * GREATEST(0.0, LEAST(1.0, 1.0 - (embedding <=> %s::vector)))
            + %s * (ts_rank_cd(text_search, {tsq_expr})
                    / (ts_rank_cd(text_search, {tsq_expr}) + 0.10))
        ) DESC
        LIMIT %s
        """
        params: list[Any] = [vec_str, tsq_param]
        params.extend(filter_params)
        params.extend([alpha, vec_str, 1.0 - alpha, tsq_param, tsq_param, max(1, int(top_k))])

        with self.db.write_connection() as conn:
            rows = self.db.execute_fetchall(conn, sql, tuple(params))

        max_fts = max((float(r.get("fts_raw") or 0.0) for r in rows), default=0.0)
        hits: list[SearchHit] = []
        for r in rows:
            dense = float(r.get("dense_score") or 0.0)
            fts_raw = float(r.get("fts_raw") or 0.0)
            lex = (fts_raw / max_fts) if (max_fts > 0.0 and fts_raw > 0.0) else 0.0
            hyb = alpha * dense + (1.0 - alpha) * lex
            raw_meta = r.get("metadata_json")
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta or {})
            chunk = DocumentChunk(
                chunk_id=str(r["chunk_id"]),
                document_name=str(r["document_name"]),
                page_number=int(r["page_number"]),
                chunk_index=int(r["chunk_index"]),
                text=str(r["text"]),
                vector=[],
                metadata=meta,
            )
            hits.append(
                SearchHit(
                    chunk=chunk,
                    dense_score=dense,
                    lexical_score=lex,
                    hybrid_score=hyb,
                    rerank_score=hyb,
                )
            )
        return hits

    def _hybrid_search_generic(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int,
        alpha: float,
        metadata_filter: dict[str, Any] | None,
    ) -> list[SearchHit]:
        clauses = ["embedding_dim = %s"]
        params: list[Any] = [len(query_vector)]
        if metadata_filter:
            if metadata_filter.get("document_name"):
                clauses.append("LOWER(document_name) LIKE %s")
                params.append(f"%{str(metadata_filter['document_name']).lower()}%")
            if metadata_filter.get("page_number") is not None:
                clauses.append("page_number = %s")
                params.append(int(metadata_filter["page_number"]))

        sql = f"""
        SELECT chunk_id, document_name, page_number, chunk_index, text, metadata_json, embedding_json
        FROM compliance_chunks
        WHERE {' AND '.join(clauses)}
        """
        with self.db.write_connection() as conn:
            rows = self.db.execute_fetchall(conn, sql, tuple(params))

        chunks: list[DocumentChunk] = []
        vectors: list[list[float]] = []
        for r in rows:
            raw_meta = r.get("metadata_json")
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta or {})
            raw_emb = r.get("embedding_json")
            vec = json.loads(raw_emb) if isinstance(raw_emb, str) else list(raw_emb or [])
            ch = DocumentChunk(
                chunk_id=str(r["chunk_id"]),
                document_name=str(r["document_name"]),
                page_number=int(r["page_number"]),
                chunk_index=int(r["chunk_index"]),
                text=str(r["text"]),
                vector=vec,
                metadata=meta,
            )
            if _matches_metadata_filter(ch, metadata_filter):
                chunks.append(ch)
                vectors.append(vec)

        if not chunks:
            return []

        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        mat /= norms

        q_vec = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12:
            q_vec /= q_norm

        dense_raw = np.clip(mat @ q_vec, 0.0, 1.0)
        bm25_raw = _bm25_scores_for_texts(query_text, [c.text for c in chunks])
        bm25_norm = bm25_raw / (bm25_raw + 3.0) if np.max(bm25_raw) > 0 else bm25_raw
        hybrid = alpha * dense_raw + (1.0 - alpha) * bm25_norm
        order = np.argsort(-hybrid)[:top_k]

        return [
            SearchHit(
                chunk=chunks[int(i)],
                dense_score=float(dense_raw[int(i)]),
                lexical_score=float(bm25_norm[int(i)]),
                hybrid_score=float(hybrid[int(i)]),
                rerank_score=float(hybrid[int(i)]),
            )
            for i in order
        ]

    def count(self) -> int:
        try:
            with self.db.write_connection() as conn:
                row = self.db.execute_fetchone(conn, "SELECT COUNT(*) AS cnt FROM compliance_chunks")
            return int(row["cnt"]) if row else 0
        except Exception:
            return 0

    def health_check(self) -> tuple[bool, str]:
        try:
            cnt = self.count()
            pgv = (
                f", pgvector={self.db.pgvector_version}"
                if (self.db.backend == "postgresql" and self.db.pgvector_enabled)
                else ""
            )
            return True, f"Ready ({self.backend_name}{pgv}), chunks_indexed={cnt}"
        except Exception as exc:
            return False, f"Unavailable ({self.backend_name}): {type(exc).__name__}"


def build_document_store(settings: Settings, db: DatabaseManager | None = None) -> DocumentStore:
    """Create the configured document store (`database`/`postgresql` with pgvector, or `local`)."""
    if settings.vector_store_backend in ("database", "postgresql"):
        try:
            if db is None:
                from routewise.storage.database import DatabaseManager

                db = DatabaseManager(settings)
                db.init_schema()
            return PostgresHybridVectorStore(db=db)
        except Exception as exc:
            logger.warning(
                "Database vector store unavailable (%s); falling back to LocalHybridVectorStore.",
                type(exc).__name__,
            )
    return LocalHybridVectorStore(settings.resolved_vector_index_path())
