import json
import math

import httpx
import pytest

from app.services.embeddings import EMBEDDING_DIM, EmbeddingError, OllamaEmbedder


def embedder_with(handler, batch_size: int = 32) -> OllamaEmbedder:
    """An embedder whose HTTP calls go to `handler` instead of the network."""
    client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return OllamaEmbedder("http://ollama.test", "bge-m3", batch_size=batch_size, client=client)


def fake_ollama(requests: list[dict]):
    """Answers like /api/embed with vectors of length 2 (not unit length) for every input."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        vector = [2.0] * EMBEDDING_DIM
        return httpx.Response(200, json={"embeddings": [vector for _ in body["input"]]})

    return handler


def test_vectors_are_normalized() -> None:
    requests: list[dict] = []

    [vector] = embedder_with(fake_ollama(requests)).embed(["hello"])

    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0)
    assert requests == [{"model": "bge-m3", "input": ["hello"]}]


def test_texts_are_sent_in_batches() -> None:
    requests: list[dict] = []
    texts = [f"text {i}" for i in range(5)]

    vectors = embedder_with(fake_ollama(requests), batch_size=2).embed(texts)

    assert len(vectors) == 5
    assert [r["input"] for r in requests] == [texts[0:2], texts[2:4], texts[4:5]]


def test_ollama_error_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": 'model "bge-m3" not found, try pulling it first'})

    with pytest.raises(EmbeddingError, match="try pulling it first"):
        embedder_with(handler).embed(["hello"])


def test_unreachable_ollama_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(EmbeddingError, match="unreachable"):
        embedder_with(handler).embed(["hello"])


def test_wrong_dimension_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1.0] * 768]})

    with pytest.raises(EmbeddingError, match="1024"):
        embedder_with(handler).embed(["hello"])
