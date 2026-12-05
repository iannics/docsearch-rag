from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.main import app
from app.models import Chunk
from app.services.embeddings import EMBEDDING_DIM, EmbeddingError, get_embedder
from tests.test_auth import auth_header, login, register

SAMPLE_TEXT = "\n\n".join(f"Paragraph {i}. " + "Some searchable words. " * 10 for i in range(10))


def make_pdf(text: str) -> bytes:
    """A minimal one-page PDF showing `text` (ASCII, no parentheses or backslashes)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return pdf


def user_headers(client: TestClient, email: str = "alice@example.com") -> dict[str, str]:
    register(client, email=email)
    return auth_header(login(client, email=email).json()["access_token"])


def upload(client: TestClient, headers: dict[str, str], filename: str, content: bytes):
    return client.post("/documents", headers=headers, files={"file": (filename, content)})


def test_upload_text_stores_chunks_with_embeddings(client: TestClient, db_session: Session) -> None:
    headers = user_headers(client)

    response = upload(client, headers, "notes.md", SAMPLE_TEXT.encode())

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "notes.md"
    assert body["size_bytes"] == len(SAMPLE_TEXT.encode())
    assert body["chunk_count"] > 1

    chunks = db_session.scalars(
        select(Chunk).where(Chunk.document_id == body["id"]).order_by(Chunk.position)
    ).all()
    assert len(chunks) == body["chunk_count"]
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk.embedding) == EMBEDDING_DIM for chunk in chunks)
    assert all(SAMPLE_TEXT[c.start_offset : c.end_offset] == c.text for c in chunks)


def test_upload_pdf_extracts_text(client: TestClient, db_session: Session) -> None:
    headers = user_headers(client)

    response = upload(client, headers, "report.pdf", make_pdf("Hello from a PDF"))

    assert response.status_code == 201
    chunk = db_session.scalars(
        select(Chunk).where(Chunk.document_id == response.json()["id"])
    ).one()
    assert "Hello from a PDF" in chunk.text


def test_upload_requires_authentication(client: TestClient) -> None:
    response = client.post("/documents", files={"file": ("a.txt", b"text")})

    assert response.status_code == 401


def test_upload_unsupported_type_is_rejected(client: TestClient) -> None:
    response = upload(client, user_headers(client), "image.png", b"\x89PNG")

    assert response.status_code == 415


def test_upload_without_text_is_rejected(client: TestClient) -> None:
    response = upload(client, user_headers(client), "empty.txt", b"   \n\n  ")

    assert response.status_code == 422


def test_upload_invalid_pdf_is_rejected(client: TestClient) -> None:
    response = upload(client, user_headers(client), "broken.pdf", b"not a pdf")

    assert response.status_code == 422


def test_upload_too_large_is_rejected(client: TestClient) -> None:
    small_limit = get_settings().model_copy(update={"max_upload_bytes": 10})
    app.dependency_overrides[get_settings] = lambda: small_limit

    response = upload(client, user_headers(client), "big.txt", b"x" * 11)

    assert response.status_code == 413


def test_upload_when_embeddings_unavailable_is_service_unavailable(
    client: TestClient, db_session: Session
) -> None:
    class DownEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("Ollama unreachable")

    app.dependency_overrides[get_embedder] = DownEmbedder
    headers = user_headers(client)

    response = upload(client, headers, "notes.txt", b"Some text")

    assert response.status_code == 503
    assert client.get("/documents", headers=headers).json() == []


def test_list_shows_only_own_documents(client: TestClient) -> None:
    alice = user_headers(client, "alice@example.com")
    bob = user_headers(client, "bob@example.com")
    upload(client, alice, "first.txt", b"Alice first")
    upload(client, alice, "second.txt", b"Alice second")
    upload(client, bob, "bob.txt", b"Bob only")

    response = client.get("/documents", headers=alice)

    assert response.status_code == 200
    assert [doc["filename"] for doc in response.json()] == ["second.txt", "first.txt"]
    assert all(doc["chunk_count"] == 1 for doc in response.json())


def test_delete_removes_document_and_chunks(client: TestClient, db_session: Session) -> None:
    headers = user_headers(client)
    document_id = upload(client, headers, "notes.md", SAMPLE_TEXT.encode()).json()["id"]

    response = client.delete(f"/documents/{document_id}", headers=headers)

    assert response.status_code == 204
    assert client.get("/documents", headers=headers).json() == []
    remaining = db_session.scalar(
        select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
    )
    assert remaining == 0


def test_cannot_delete_another_users_document(client: TestClient) -> None:
    alice = user_headers(client, "alice@example.com")
    bob = user_headers(client, "bob@example.com")
    document_id = upload(client, alice, "a.txt", b"Alice text").json()["id"]

    response = client.delete(f"/documents/{document_id}", headers=bob)

    assert response.status_code == 404
    assert len(client.get("/documents", headers=alice).json()) == 1
