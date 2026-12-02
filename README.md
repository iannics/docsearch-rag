# docsearch-rag

A document archive with semantic search. Upload documents, search them by meaning, and ask
questions that are answered with citations to the source passages. Embeddings and the answering
model run locally.

> Work in progress: the current version provides user accounts with JWT authentication.

## Stack

- **API:** FastAPI, Python 3.12
- **Database:** PostgreSQL 17 with the pgvector extension, SQLAlchemy 2.0, Alembic migrations
- **Auth:** OAuth2 password flow, JWT (PyJWT, HS256), Argon2id password hashing (pwdlib)
- **Tooling:** uv, Docker Compose, pytest

## API

| Method | Path             | Auth   | Description                                  |
|--------|------------------|--------|----------------------------------------------|
| GET    | `/health`        | –      | Service and database status                  |
| POST   | `/auth/register` | –      | Create an account (`{email, password}`)      |
| POST   | `/auth/login`    | –      | Form `username`/`password`, returns a JWT    |
| GET    | `/auth/me`       | Bearer | Current user                                 |

In the Swagger UI (`/docs`) use the **Authorize** button with your email and password.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and Docker.

```bash
cp .env.example .env        # then edit the values (JWT_SECRET_KEY: openssl rand -hex 32)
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
  models.py      SQLAlchemy ORM models
  schemas.py     Pydantic request/response models
  security.py    password hashing, JWT creation and validation
  deps.py        shared dependencies (current user)
  routers/       HTTP endpoints grouped by feature
  main.py        FastAPI application
alembic/         database migrations
docker/          container init scripts
tests/           pytest suite
```
