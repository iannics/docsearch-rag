"""Text embeddings computed by a local Ollama server."""

import math
from functools import lru_cache
from typing import Protocol

import httpx

from app.config import get_settings

# Fixed by the database schema (chunks.embedding is vector(1024)): changing the model
# to one with a different dimension requires a migration.
EMBEDDING_DIM = 1024


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One unit-length vector of EMBEDDING_DIM floats per text."""
        ...


class EmbeddingError(RuntimeError):
    """The embedding service is unreachable or returned an unusable answer."""


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        batch_size: int = 32,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._batch_size = batch_size
        # One client per embedder: it keeps connections open between requests (and is thread-safe).
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Batches keep each request (and Ollama's memory use) bounded for long documents.
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(texts[i : i + self._batch_size]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.post("/api/embed", json={"model": self._model, "input": texts})
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Ollama unreachable: {exc}") from exc
        if response.is_error:
            # Ollama explains the problem in {"error": "..."}, e.g. a model that was never pulled.
            raise EmbeddingError(f"Ollama error {response.status_code}: {response.text}")

        vectors: list[list[float]] = response.json()["embeddings"]
        if len(vectors) != len(texts):
            raise EmbeddingError(f"expected {len(texts)} vectors, got {len(vectors)}")
        if any(len(vector) != EMBEDDING_DIM for vector in vectors):
            raise EmbeddingError(f"{self._model} does not produce {EMBEDDING_DIM}-d vectors")
        return [_normalize(vector) for vector in vectors]


def _normalize(vector: list[float]) -> list[float]:
    """Scale to unit length, so cosine similarity becomes a plain dot product."""
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    return OllamaEmbedder(
        settings.ollama_base_url,
        settings.embedding_model,
        timeout=settings.embedding_timeout_seconds,
    )
