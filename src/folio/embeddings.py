"""Local offline embedding providers (FastEmbed ONNX default + deterministic hash fallback)."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Sequence
from typing import Any, Protocol

from folio.config import DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL

_WORD_RE = re.compile(r"[a-z0-9]+")
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingProvider(Protocol):
    """Protocol implemented by all local Folio embedding backends."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def normalize_l2(vec: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of ``vec`` (or zero vector if norm is 0)."""
    norm_sq = sum(v * v for v in vec)
    if norm_sq <= 0.0:
        return [0.0] * len(vec)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [float(v) * inv_norm for v in vec]


class HashEmbedder:
    """Deterministic zero-download local n-gram hashed unit-vector embedder.

    Useful for strictly air-gapped environments (``FOLIO_EMBEDDER=hash``) and fast offline tests.
    """

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIM) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        self._dimension = dimension
        self._model_name = f"folio-local-hash-{dimension}"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        words = _WORD_RE.findall(text.lower())
        if not words:
            return vec

        features: list[tuple[str, float]] = []
        for word in words:
            features.append((f"w:{word}", 2.0))
            if len(word) >= 4:
                padded = f"<{word}>"
                for n in (3, 4):
                    for i in range(len(padded) - n + 1):
                        features.append((f"g{n}:{padded[i : i + n]}", 0.5))

        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i + 1]}", 1.5))

        dim = self._dimension
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        return normalize_l2(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_single(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_single(query)


class FastEmbedProvider:
    """Offline ONNX embedding provider backed by ``fastembed`` (zero PyTorch, CPU-friendly)."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        cache_dir: str | None = None,
        dimension: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = (
            cache_dir
            or os.environ.get("FOLIO_EMBEDDING_CACHE")
            or os.environ.get("FASTEMBED_CACHE_PATH")
            or None
        )
        self._dimension = dimension
        self._client: Any | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_client(self) -> Any:
        if self._client is None:
            from fastembed import TextEmbedding

            kwargs: dict[str, Any] = {"model_name": self._model_name}
            if self._cache_dir:
                kwargs["cache_dir"] = self._cache_dir
            self._client = TextEmbedding(**kwargs)
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        raw_vecs = list(client.embed(list(texts)))
        result = [normalize_l2([float(x) for x in vec]) for vec in raw_vecs]
        if result:
            self._dimension = len(result[0])
        return result

    def embed_query(self, query: str) -> list[float]:
        prefixed = (
            f"{_BGE_QUERY_PREFIX}{query}"
            if "bge-" in self._model_name.lower() and not query.startswith(_BGE_QUERY_PREFIX)
            else query
        )
        client = self._get_client()
        raw_vecs = list(client.embed([prefixed]))
        if not raw_vecs:
            return [0.0] * self._dimension
        vec = normalize_l2([float(x) for x in raw_vecs[0]])
        self._dimension = len(vec)
        return vec


def create_embedder(
    kind: str | None = None,
    *,
    model_name: str | None = None,
    cache_dir: str | None = None,
    dimension: int = DEFAULT_EMBEDDING_DIM,
) -> EmbeddingProvider:
    """Instantiate the configured local embedding provider."""
    selected = (kind or os.environ.get("FOLIO_EMBEDDER") or "fastembed").strip().lower()
    if selected == "hash":
        return HashEmbedder(dimension=dimension)
    if selected == "fastembed":
        resolved_model = (
            model_name or os.environ.get("FOLIO_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        )
        return FastEmbedProvider(
            model_name=resolved_model,
            cache_dir=cache_dir,
            dimension=dimension,
        )
    raise ValueError(f"Unknown embedder backend {selected!r}. Expected 'fastembed' or 'hash'.")
