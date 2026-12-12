"""Local embedding providers for RAG and semantic caching.

Providers:
1. `hashing` (default): Zero-download, deterministic 384-d word + character n-gram
   feature hashing in pure NumPy. Runs in <1 ms on CPU and works in CI with no internet.
   Limitation: Captures lexical & subword overlap well, but not deep semantic synonyms.
2. `sentence_transformers` (optional): True semantic embeddings locally on CPU
   (e.g., `BAAI/bge-small-en-v1.5`, ~130 MB download, ~400 MB RAM).
3. `ollama` (optional): Local Ollama embedding model (e.g., `nomic-embed-text`).
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np

from routewise.config import Settings
from routewise.observability.logging_config import get_logger

logger = get_logger("routewise.rag.embeddings")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


class BaseEmbedder(ABC):
    provider_name: str
    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into unit-normalized float vectors."""

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class HashingEmbedder(BaseEmbedder):
    """Lightweight, zero-download local embedder combining word tokens, bigrams, and char trigrams."""

    def __init__(self, dimension: int = 384) -> None:
        self.provider_name = "hashing"
        self.dimension = dimension

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return val % self.dimension, sign

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = (text or "").lower()
        tokens = _TOKEN_RE.findall(lowered)

        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 2.0
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for i in range(len(padded) - 2):
                    cidx, csign = self._hash_feature(f"c:{padded[i:i+3]}")
                    vec[cidx] += csign * 0.45

        for i in range(len(tokens) - 1):
            bidx, bsign = self._hash_feature(f"b:{tokens[i]}_{tokens[i+1]}")
            vec[bidx] += bsign * 1.4

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class SentenceTransformerEmbedder(BaseEmbedder):
    """Optional local dense neural embeddings via sentence-transformers (CPU-friendly)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.provider_name = f"sentence_transformers:{model_name}"
        self._model = SentenceTransformer(model_name, device="cpu")
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return [emb.astype(float).tolist() for emb in embeddings]


class OllamaEmbedder(BaseEmbedder):
    """Optional local embeddings served by Ollama (e.g., `ollama pull nomic-embed-text`)."""

    def __init__(self, base_url: str, model_name: str, timeout: float = 15.0) -> None:
        self.provider_name = f"ollama:{model_name}"
        # Convert OpenAI-style /v1 URL back to Ollama root if needed
        self.api_root = base_url.rstrip("/").removesuffix("/v1")
        self.model_name = model_name
        self.timeout = timeout
        self.dimension = 768

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for text in texts:
                resp = client.post(
                    f"{self.api_root}/api/embeddings",
                    json={"model": self.model_name, "prompt": text},
                )
                resp.raise_for_status()
                vec = np.asarray(resp.json()["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-12:
                    vec /= norm
                self.dimension = len(vec)
                vectors.append(vec.tolist())
        return vectors


def build_embedder(settings: Settings) -> BaseEmbedder:
    """Factory that constructs the configured embedder with safe fallback to hashing."""
    if settings.embedding_provider == "sentence_transformers":
        try:
            return SentenceTransformerEmbedder(settings.embedding_model)
        except Exception as exc:
            logger.warning(
                "Could not load sentence-transformers (%s); falling back to HashingEmbedder.",
                exc,
            )
            return HashingEmbedder()

    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(settings.llm_base_url, settings.embedding_model)

    return HashingEmbedder()
