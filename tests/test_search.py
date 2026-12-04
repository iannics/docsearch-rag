import math

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.main import app
from app.models import Chunk, Document
from app.services.embeddings import EMBEDDING_DIM, EmbeddingError, get_embedder
from tests.test_documents import user_headers


def vector(x: float, y: float) -> list[float]:
    """A unit vector in the plane of the first two axes: cosine similarity with
    vector(1, 0) is its normalized x component, which makes the expected order obvious."""
    norm = math.hypot(x, y)
    v = [0.0] * EMBEDDING_DIM
    v[0], v[1] = x / norm, y / norm
    return v


QUERY = "the query"


class QueryEmbedder:
    """Maps the test query to vector(1, 0)."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        assert texts == [QUERY]
        return [vector(1, 0)]


@pytest.fixture(autouse=True)
def query_embedder(client: TestClient) -> None:
    """Replaces the embedder installed by `client` (hence the dependency on it)."""
    app.dependency_overrides[get_embedder] = QueryEmbedder


def set_min_similarity(value: float) -> None:
    settings = get_settings().model_copy(update={"min_similarity": value})
    app.dependency_overrides[get_settings] = lambda: settings


def user_id(client: TestClient, headers: dict[str, str]) -> int:
    return client.get("/auth/me", headers=headers).json()["id"]


def add_document(
    db: Session, owner_id: int, filename: str, vectors: dict[str, list[float]]
) -> Document:
    """Store a document whose chunks have the given texts and hand-made embeddings."""
    document = Document(
        owner_id=owner_id,
        filename=filename,
        size_bytes=0,
        chunks=[
            Chunk(position=i, text=t, start_offset=0, end_offset=len(t), embedding=v)
            for i, (t, v) in enumerate(vectors.items())
        ],
    )
    db.add(document)
    db.flush()
    return document


def search(client: TestClient, headers: dict[str, str], top_k: int = 5):
    return client.post("/search", headers=headers, json={"query": QUERY, "top_k": top_k})


def test_results_are_ordered_by_similarity(client: TestClient, db_session: Session) -> None:
    set_min_similarity(-1.0)
    headers = user_headers(client)
    document = add_document(
        db_session,
        user_id(client, headers),
        "notes.txt",
        {
            "orthogonal": vector(0, 1),
            "exact": vector(1, 0),
            "opposite": vector(-1, 0),
            "close": vector(0.8, 0.6),
        },
    )

    response = search(client, headers)

    assert response.status_code == 200
    body = response.json()
    assert [r["text"] for r in body] == ["exact", "close", "orthogonal", "opposite"]
    assert [r["score"] for r in body] == pytest.approx([1.0, 0.8, 0.0, -1.0], abs=1e-3)
    assert body[0]["document_id"] == document.id
    assert body[0]["filename"] == "notes.txt"
    assert body[0]["position"] == 1


def test_top_k_limits_results(client: TestClient, db_session: Session) -> None:
    set_min_similarity(-1.0)
    headers = user_headers(client)
    add_document(
        db_session,
        user_id(client, headers),
        "notes.txt",
        {f"chunk {i}": vector(1, i) for i in range(5)},
    )

    response = search(client, headers, top_k=2)

    assert [r["text"] for r in response.json()] == ["chunk 0", "chunk 1"]


def test_results_below_min_similarity_are_dropped(
    client: TestClient, db_session: Session
) -> None:
    set_min_similarity(0.5)
    headers = user_headers(client)
    add_document(
        db_session,
        user_id(client, headers),
        "notes.txt",
        {"close": vector(0.8, 0.6), "far": vector(0.3, 0.95)},
    )

    response = search(client, headers)

    assert [r["text"] for r in response.json()] == ["close"]


def test_no_documents_gives_empty_list(client: TestClient) -> None:
    response = search(client, user_headers(client))

    assert response.status_code == 200
    assert response.json() == []


def test_users_only_see_their_own_chunks(client: TestClient, db_session: Session) -> None:
    set_min_similarity(-1.0)
    alice = user_headers(client, "alice@example.com")
    bob = user_headers(client, "bob@example.com")
    add_document(db_session, user_id(client, alice), "alice.txt", {"alice": vector(0, 1)})
    add_document(db_session, user_id(client, bob), "bob.txt", {"bob": vector(1, 0)})

    response = search(client, alice)

    assert [r["filename"] for r in response.json()] == ["alice.txt"]


def test_index_scan_still_finds_own_chunks_behind_other_users(
    client: TestClient, db_session: Session
) -> None:
    """Through the HNSW index, the owner filter runs after the index has picked candidates.

    Bob owns more near-perfect matches than one index pass returns (hnsw.ef_search = 40);
    Alice's only chunk is further away. Without an iterative scan her search would be empty.
    """
    set_min_similarity(-1.0)
    alice = user_headers(client, "alice@example.com")
    bob = user_headers(client, "bob@example.com")
    add_document(
        db_session,
        user_id(client, bob),
        "bob.txt",
        {f"bob {i}": vector(1, i / 1000) for i in range(60)},
    )
    add_document(db_session, user_id(client, alice), "alice.txt", {"alice": vector(0.5, 1)})
    # With this little data the planner would rather fetch Alice's chunks through the owner_id
    # index and sort them (exact, and correct). Forbidding scans and sorts leaves the HNSW
    # index as the only way to produce the ORDER BY, as on a large table.
    db_session.execute(text("SET LOCAL enable_seqscan = off"))
    db_session.execute(text("SET LOCAL enable_sort = off"))

    response = search(client, alice)

    assert [r["text"] for r in response.json()] == ["alice"]


def test_search_requires_authentication(client: TestClient) -> None:
    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 401


@pytest.mark.parametrize("payload", [{"query": "   "}, {"query": QUERY, "top_k": 0}])
def test_invalid_request_is_rejected(client: TestClient, payload: dict) -> None:
    response = client.post("/search", headers=user_headers(client), json=payload)

    assert response.status_code == 422


def test_search_when_embeddings_unavailable_is_service_unavailable(
    client: TestClient,
) -> None:
    class DownEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("Ollama unreachable")

    app.dependency_overrides[get_embedder] = DownEmbedder

    response = search(client, user_headers(client))

    assert response.status_code == 503
