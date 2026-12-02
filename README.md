# docsearch-rag

A document archive with semantic search. Upload documents, search them by meaning, and ask
questions that are answered with citations to the source passages. Embeddings and the answering
model run locally.

> Work in progress: the current version provides the service skeleton and the database.

## Stack

- **API:** FastAPI, Python 3.12
- **Database:** PostgreSQL 17 with the pgvector extension, SQLAlchemy 2.0, Alembic migrations
- **Tooling:** uv, Docker Compose, pytest

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and Docker.

```bash
cp .env.example .env        # then edit the values
uv sync                     # install dependencies into .venv
docker compose up -d --build
curl localhost:8000/health  # {"status":"ok","db":"ok"}
```

Interactive API docs: http://localhost:8000/docs

## Tests

The tests run against a real PostgreSQL database (`<POSTGRES_DB>_test`, created on the first
start of the `db` container). Each test runs inside a transaction that is rolled back.

```bash
docker compose up -d db
uv run pytest
```

## Project layout

```
app/
  config.py      settings loaded from the environment / .env
  db.py          engine, session factory, request-scoped session dependency
  main.py        FastAPI application and routes
alembic/         database migrations
docker/          container init scripts
tests/           pytest suite
```
