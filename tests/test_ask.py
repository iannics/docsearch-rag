import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.llm import LLMError, get_llm
from app.main import app
from app.routers.ask import NO_PASSAGES_ANSWER
from app.services.embeddings import EmbeddingError, get_embedder
from app.services.prompting import SYSTEM_PROMPT
from tests.test_documents import user_headers
from tests.test_search import (
    QUERY,
    QueryEmbedder,
    add_document,
    set_min_similarity,
    user_id,
    vector,
)


class FakeLLM:
    """Returns a fixed answer and records the prompts it receives."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.answer


@pytest.fixture(autouse=True)
def query_embedder(client: TestClient) -> None:
    """Replaces the embedder installed by `client` (hence the dependency on it)."""
    app.dependency_overrides[get_embedder] = QueryEmbedder
    set_min_similarity(0.5)


def use_llm(llm) -> None:
    app.dependency_overrides[get_llm] = lambda: llm


def ask(client: TestClient, headers: dict[str, str]):
    return client.post("/ask", headers=headers, json={"question": QUERY})


def add_notes(client: TestClient, db: Session, headers: dict[str, str]) -> None:
    """Passages ranked [1] exact, [2] close, [3] fair; "unrelated" is below the threshold."""
    add_document(
        db,
        user_id(client, headers),
        "notes.txt",
        {
            "fair": vector(0.6, 0.8),
            "exact": vector(1, 0),
            "unrelated": vector(0, 1),
            "close": vector(0.8, 0.6),
        },
    )


def test_answer_cites_the_numbered_passages(client: TestClient, db_session: Session) -> None:
    headers = user_headers(client)
    add_notes(client, db_session, headers)
    llm = FakeLLM("Mostly [2], partly [1][2].")
    use_llm(llm)

    response = ask(client, headers)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Mostly [2], partly [1][2]."
    # Only cited passages, in order of first citation, each with the number used in the answer.
    assert [(s["citation"], s["text"]) for s in body["sources"]] == [(2, "close"), (1, "exact")]
    assert body["sources"][0]["filename"] == "notes.txt"
    assert body["sources"][0]["score"] == pytest.approx(0.8, abs=1e-3)


def test_prompt_holds_the_question_and_the_relevant_passages(
    client: TestClient, db_session: Session
) -> None:
    headers = user_headers(client)
    add_notes(client, db_session, headers)
    llm = FakeLLM("[1]")
    use_llm(llm)

    ask(client, headers)

    [(system, prompt)] = llm.calls
    assert system == SYSTEM_PROMPT
    assert "[1] (from notes.txt)\nexact" in prompt
    assert "[2] (from notes.txt)\nclose" in prompt
    assert "[3] (from notes.txt)\nfair" in prompt
    assert "unrelated" not in prompt
    assert prompt.endswith(f"Question: {QUERY}")


def test_answer_without_citations_has_no_sources(
    client: TestClient, db_session: Session
) -> None:
    headers = user_headers(client)
    add_notes(client, db_session, headers)
    use_llm(FakeLLM("I don't know. [9]"))

    response = ask(client, headers)

    assert response.json() == {"answer": "I don't know. [9]", "sources": []}


def test_model_is_not_called_without_relevant_passages(
    client: TestClient, db_session: Session
) -> None:
    headers = user_headers(client)
    add_document(db_session, user_id(client, headers), "notes.txt", {"far": vector(0, 1)})
    # The default LLM override fails the test if it is called.

    response = ask(client, headers)

    assert response.status_code == 200
    assert response.json() == {"answer": NO_PASSAGES_ANSWER, "sources": []}


def test_other_users_passages_are_not_used(client: TestClient, db_session: Session) -> None:
    alice = user_headers(client, "alice@example.com")
    bob = user_headers(client, "bob@example.com")
    add_notes(client, db_session, bob)

    response = ask(client, alice)

    assert response.json() == {"answer": NO_PASSAGES_ANSWER, "sources": []}


def test_model_unavailable_is_service_unavailable(
    client: TestClient, db_session: Session
) -> None:
    class DownLLM:
        def generate(self, system: str, prompt: str) -> str:
            raise LLMError("Ollama unreachable")

    headers = user_headers(client)
    add_notes(client, db_session, headers)
    use_llm(DownLLM())

    response = ask(client, headers)

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama unreachable"


def test_embeddings_unavailable_is_service_unavailable(client: TestClient) -> None:
    class DownEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("Ollama unreachable")

    app.dependency_overrides[get_embedder] = DownEmbedder

    response = ask(client, user_headers(client))

    assert response.status_code == 503


def test_ask_requires_authentication(client: TestClient) -> None:
    response = client.post("/ask", json={"question": QUERY})

    assert response.status_code == 401


def test_blank_question_is_rejected(client: TestClient) -> None:
    response = client.post("/ask", headers=user_headers(client), json={"question": "  "})

    assert response.status_code == 422
