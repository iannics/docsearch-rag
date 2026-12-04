# docsearch-rag

A document archive with semantic search. Upload documents, search them by meaning, and ask
questions that are answered with citations to the source passages. Embeddings and the answering
model run locally.

> Work in progress: the current version provides user accounts, document upload and semantic
> search. Question answering is not implemented yet.

## Stack

- **API:** FastAPI, Python 3.12
- **Database:** PostgreSQL 17 with the pgvector extension, SQLAlchemy 2.0, Alembic migrations
- **Auth:** OAuth2 password flow, JWT (PyJWT, HS256), Argon2id password hashing (pwdlib)
- **Embeddings:** [`bge-m3`](https://ollama.com/library/bge-m3) served by a local Ollama
  (1024 dimensions, multilingual: a question in Italian finds passages in English)
- **Search:** cosine distance with pgvector, HNSW index
- **Tooling:** uv, Docker Compose, pytest

## API

| Method | Path             | Auth   | Description                                  |
|--------|------------------|--------|----------------------------------------------|
| GET    | `/health`        | –      | Service and database status                  |
| POST   | `/auth/register` | –      | Create an account (`{email, password}`)      |
| POST   | `/auth/login`    | –      | Form `username`/`password`, returns a JWT    |
| GET    | `/auth/me`       | Bearer | Current user                                 |
| POST   | `/documents`     | Bearer | Upload a `.txt`, `.md` or `.pdf` file        |
| GET    | `/documents`     | Bearer | List your documents                          |
| DELETE | `/documents/{id}`| Bearer | Delete a document and its passages           |
| POST   | `/search`        | Bearer | `{query, top_k}`: your most similar passages |

In the Swagger UI (`/docs`) use the **Authorize** button with your email and password.

## How it works

1. **Upload:** the text is extracted (pypdf for PDFs) and split into chunks of about
   1000 characters with 150 characters of overlap, cutting at paragraph, line, sentence or word
   boundaries when possible. Each chunk is embedded and stored with its character offsets.
2. **Search:** the query is embedded with the same model and compared to the user's chunks
   by cosine similarity. Results below `MIN_SIMILARITY` are dropped, so an unrelated query
   returns an empty list rather than the least bad matches.

The HNSW index is approximate and is searched before the per-user filter is applied; the
search enables pgvector's iterative index scan so that a user still gets their own results
when other users own most of the nearest chunks.

Possible extension: hybrid search, combining vector similarity with full-text ranking
(PostgreSQL `tsvector` or BM25) to catch exact terms such as names and codes.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/), Docker and [Ollama](https://ollama.com)
running on the host (natively, so it can use the GPU).

```bash
ollama pull bge-m3
cp .env.example .env        # then edit the values (JWT_SECRET_KEY: openssl rand -hex 32)
uv sync                     # install dependencies into .venv
docker compose up -d --build
curl localhost:8000/health  # {"status":"ok","db":"ok"}
```

Interactive API docs: http://localhost:8000/docs

## Tests

The tests run against a real PostgreSQL database (`<POSTGRES_DB>_test`, created on the first
start of the `db` container). Each test runs inside a transaction that is rolled back.
Embeddings are replaced by fakes, so the tests need neither Ollama nor a model.

```bash
docker compose up -d db
uv run pytest
```

## Project layout

```
app/
  config.py      settings loaded from the environment / .env
  db.py          engine, session factory, request-scoped session dependency
  models.py      SQLAlchemy ORM models
  schemas.py     Pydantic request/response models
  security.py    password hashing, JWT creation and validation
  deps.py        shared dependencies (current user)
  services/      text extraction, chunking, embeddings, retrieval
  routers/       HTTP endpoints grouped by feature
  main.py        FastAPI application
alembic/         database migrations
docker/          container init scripts
tests/           pytest suite
```
