"""Hybrid vector + lexical document stores (Local file-backed store and Weaviate).

Two backends share the exact same `DocumentStore` interface:
1. `LocalHybridVectorStore` (default):
   - Zero-Docker, tiny footprint (<20 MB RAM), stores chunks + vectors in JSON.
   - Computes dense cosine similarity (NumPy) + Okapi BM25 lexical score and fuses
     them using `alpha * dense + (1 - alpha) * bm25_norm`.
2. `WeaviateHybridVectorStore` (Docker Compose):
   - Connects to local Weaviate (`cr.weaviate.io/semitechnologies/weaviate:1.27.0`)
     configured with `DEFAULT_VECTORIZER_MODULE=none` (BYO local embeddings).
   - Executes native Weaviate `hybrid(query=..., vector=..., alpha=...)` search.
"""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from routewise.config import Settings
from routewise.observability.logging_config import get_logger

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


class DocumentStore(ABC):
    backend_name: str

    @abstractmethod
    def clear_and_upsert(self, chunks: list[DocumentChunk]) -> int:
        """Replace indexed compliance chunks cleanly."""

    @abstractmethod
    def hybrid_search(
        self, query_text: str, query_vector: list[float], top_k: int = 5, alpha: float = 0.55
    ) -> list[SearchHit]:
        """Run hybrid (dense + BM25 lexical) search."""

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
        self._doc_tokens: list[list[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._matrix: np.ndarray | None = None
        self._load_if_exists()

    def _rebuild_memory_structures(self) -> None:
        self._doc_tokens = [_WORD_RE.findall(c.text.lower()) for c in self._chunks]
        self._df = Counter()
        for toks in self._doc_tokens:
            for t in set(toks):
                self._df[t] += 1
        self._avgdl = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )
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

    def _bm25_scores(self, query_text: str) -> np.ndarray:
        n_docs = len(self._chunks)
        if n_docs == 0:
            return np.zeros(0, dtype=np.float32)
        q_tokens = _WORD_RE.findall(query_text.lower())
        if not q_tokens:
            return np.zeros(n_docs, dtype=np.float32)

        k1 = 1.5
        b = 0.75
        scores = np.zeros(n_docs, dtype=np.float32)
        for i, doc_toks in enumerate(self._doc_tokens):
            if not doc_toks:
                continue
            tf = Counter(doc_toks)
            dl = len(doc_toks)
            s = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(self._avgdl, 1.0)))
                s += idf * (freq * (k1 + 1.0)) / denom
            scores[i] = s
        return scores

    def hybrid_search(
        self, query_text: str, query_vector: list[float], top_k: int = 5, alpha: float = 0.55
    ) -> list[SearchHit]:
        if not self._chunks or self._matrix is None:
            return []

        q_vec = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12:
            q_vec /= q_norm

        dense_raw = np.clip(self._matrix @ q_vec, 0.0, 1.0)
        bm25_raw = self._bm25_scores(query_text)
        # Smooth saturation normalization for BM25 so single-match queries stay calibrated
        bm25_norm = bm25_raw / (bm25_raw + 3.0) if np.max(bm25_raw) > 0 else bm25_raw

        hybrid = alpha * dense_raw + (1.0 - alpha) * bm25_norm
        order = np.argsort(-hybrid)[:top_k]

        hits: list[SearchHit] = []
        for idx in order:
            i = int(idx)
            hits.append(
                SearchHit(
                    chunk=self._chunks[i],
                    dense_score=float(dense_raw[i]),
                    lexical_score=float(bm25_norm[i]),
                    hybrid_score=float(hybrid[i]),
                    rerank_score=float(hybrid[i]),
                )
            )
        return hits

    def count(self) -> int:
        return len(self._chunks)

    def health_check(self) -> tuple[bool, str]:
        return True, f"Ready (local_hybrid), chunks_indexed={len(self._chunks)}"


class WeaviateHybridVectorStore(DocumentStore):
    """Local Weaviate v4 client with native hybrid (BM25 + BYO dense vector) search."""

    backend_name = "weaviate"
    COLLECTION_NAME = "RouteWiseComplianceChunk"

    def __init__(self, host: str, http_port: int, grpc_port: int) -> None:
        self.host = host
        self.http_port = http_port
        self.grpc_port = grpc_port

    def _connect(self):
        import weaviate

        return weaviate.connect_to_local(
            host=self.host,
            port=self.http_port,
            grpc_port=self.grpc_port,
        )

    def _ensure_collection(self, client) -> None:
        from weaviate.classes.config import Configure, DataType, Property

        if not client.collections.exists(self.COLLECTION_NAME):
            client.collections.create(
                name=self.COLLECTION_NAME,
                vectorizer_config=Configure.Vectorizer.none(),
                properties=[
                    Property(name="chunk_id", data_type=DataType.TEXT),
                    Property(name="document_name", data_type=DataType.TEXT),
                    Property(name="page_number", data_type=DataType.INT),
                    Property(name="chunk_index", data_type=DataType.INT),
                    Property(name="text", data_type=DataType.TEXT),
                ],
            )

    def clear_and_upsert(self, chunks: list[DocumentChunk]) -> int:
        with self._connect() as client:
            if client.collections.exists(self.COLLECTION_NAME):
                client.collections.delete(self.COLLECTION_NAME)
            self._ensure_collection(client)
            col = client.collections.get(self.COLLECTION_NAME)
            with col.batch.dynamic() as batch:
                for c in chunks:
                    batch.add_object(
                        properties={
                            "chunk_id": c.chunk_id,
                            "document_name": c.document_name,
                            "page_number": c.page_number,
                            "chunk_index": c.chunk_index,
                            "text": c.text,
                        },
                        vector=c.vector,
                    )
        logger.info("Indexed %d chunks into local Weaviate.", len(chunks))
        return len(chunks)

    def hybrid_search(
        self, query_text: str, query_vector: list[float], top_k: int = 5, alpha: float = 0.55
    ) -> list[SearchHit]:
        from weaviate.classes.query import MetadataQuery

        with self._connect() as client:
            if not client.collections.exists(self.COLLECTION_NAME):
                return []
            col = client.collections.get(self.COLLECTION_NAME)
            response = col.query.hybrid(
                query=query_text,
                vector=query_vector,
                alpha=alpha,
                limit=top_k,
                return_metadata=MetadataQuery(score=True),
            )
            hits: list[SearchHit] = []
            for obj in response.objects:
                props = obj.properties
                score = float(obj.metadata.score or 0.0)
                chunk = DocumentChunk(
                    chunk_id=str(props.get("chunk_id", "")),
                    document_name=str(props.get("document_name", "")),
                    page_number=int(props.get("page_number", 1)),
                    chunk_index=int(props.get("chunk_index", 0)),
                    text=str(props.get("text", "")),
                    vector=[],
                )
                hits.append(
                    SearchHit(
                        chunk=chunk,
                        dense_score=score,
                        lexical_score=score,
                        hybrid_score=score,
                        rerank_score=score,
                    )
                )
            return hits

    def count(self) -> int:
        try:
            with self._connect() as client:
                if not client.collections.exists(self.COLLECTION_NAME):
                    return 0
                col = client.collections.get(self.COLLECTION_NAME)
                agg = col.aggregate.over_all(total_count=True)
                return int(agg.total_count or 0)
        except Exception:
            return 0

    def health_check(self) -> tuple[bool, str]:
        try:
            with self._connect() as client:
                ready = client.is_ready()
            return bool(ready), f"Connected (weaviate), chunks_indexed={self.count()}"
        except Exception as exc:
            return False, f"Unavailable (weaviate): {type(exc).__name__}"


def build_document_store(settings: Settings) -> DocumentStore:
    """Create configured vector store; gracefully fall back to LocalHybridVectorStore if needed."""
    if settings.vector_store_backend == "weaviate":
        wv = WeaviateHybridVectorStore(
            host=settings.weaviate_host,
            http_port=settings.weaviate_http_port,
            grpc_port=settings.weaviate_grpc_port,
        )
        ok, msg = wv.health_check()
        if ok:
            return wv
        logger.warning(
            "Weaviate requested but unreachable (%s); falling back to LocalHybridVectorStore.",
            msg,
        )
    return LocalHybridVectorStore(settings.resolved_vector_index_path())
