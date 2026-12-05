# docsearch-rag

[![CI](https://github.com/iannics/docsearch-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/iannics/docsearch-rag/actions/workflows/ci.yml)

A document archive with semantic search. Upload documents, search them by meaning, and ask
questions that are answered with citations to the source passages. Embeddings and the answering
model run locally: no document leaves the machine.

## Stack

- **API:** FastAPI, Python 3.12
- **Database:** PostgreSQL 17 with the pgvector extension, SQLAlchemy 2.0, Alembic migrations
- **Auth:** OAuth2 password flow, JWT (PyJWT, HS256), Argon2id password hashing (pwdlib)
- **Embeddings:** [`bge-m3`](https://ollama.com/library/bge-m3) served by a local Ollama
  (1024 dimensions, multilingual: a question in Italian finds passages in English)
- **Search:** cosine distance with pgvector, HNSW index
- **Answers:** [`qwen3:8b`](https://ollama.com/library/qwen3) served by the same Ollama,
  called over HTTP with httpx (no LLM framework)
- **Tooling:** uv, Docker Compose, pytest, ruff, ty

## API

| Method | Path             | Auth   | Description                                          |
|--------|------------------|--------|------------------------------------------------------|
| GET    | `/health`        | –      | Service and database status                          |
| POST   | `/auth/register` | –      | Create an account (`{email, password}`)              |
| POST   | `/auth/login`    | –      | Form `username`/`password`, returns a JWT            |
| GET    | `/auth/me`       | Bearer | Current user                                         |
| POST   | `/documents`     | Bearer | Upload a `.txt`, `.md` or `.pdf` file                |
| GET    | `/documents`     | Bearer | List your documents                                  |
| DELETE | `/documents/{id}`| Bearer | Delete a document and its passages                   |
| POST   | `/search`        | Bearer | `{query, top_k}`: your most similar passages         |
| POST   | `/ask`           | Bearer | `{question}`: an answer citing your passages         |

In the Swagger UI (`/docs`) use the **Authorize** button with your email and password.

Example `/ask` response:

```json
{
  "answer": "La Gioconda è stata dipinta da Leonardo da Vinci [1], tra il 1503 e il 1519 [2].",
  "sources": [
    {"citation": 1, "document_id": 3, "filename": "leonardo.pdf", "chunk_id": 41,
     "position": 0, "score": 0.68, "text": "...", "start_offset": 0, "end_offset": 987},
    {"citation": 2, "...": "..."}
  ]
}
```

## How it works

```
upload ──> extract text ──> chunk ──> embed (bge-m3) ──> PostgreSQL + pgvector
                                                              │
question ──> embed (bge-m3) ──> nearest chunks of this user ──┘
                                     │
                                     └──> numbered prompt ──> qwen3:8b ──> answer + cited sources
```

1. **Upload:** the text is extracted (pypdf for PDFs) and split into chunks of about
   1000 characters with 150 characters of overlap, cutting at paragraph, line, sentence or word
   boundaries when possible. Each chunk is embedded and stored with its character offsets.
2. **Search:** the query is embedded with the same model and compared to the user's chunks
   by cosine similarity. Results below `MIN_SIMILARITY` are dropped, so an unrelated query
   returns an empty list rather than the least bad matches.
3. **Ask:** the `ASK_TOP_K` best passages above the threshold are numbered `[1]`, `[2]`, ... and
   sent to the model with instructions to answer only from them, cite them by number, answer
   in the language of the question and say so when the passages do not contain the answer.
   The response lists only the passages the answer actually cites. If no passage reaches the
   threshold, the model is not called.

The HNSW index is approximate and is searched before the per-user filter is applied; the
search enables pgvector's iterative index scan so that a user still gets their own results
when other users own most of the nearest chunks.

The language model sits behind a one-method interface (`generate(system, prompt)`); providers
are registered in `app/llm/__init__.py` and selected with `LLM_PROVIDER`.

Possible extensions: hybrid search, combining vector similarity with full-text ranking
(PostgreSQL `tsvector` or BM25) to catch exact terms such as names and codes; streaming the
answer token by token.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/), Docker and [Ollama](https://ollama.com)
running on the host (natively, so it can use the GPU; the API container reaches it at
`host.docker.internal:11434`).

```bash
ollama pull bge-m3
ollama pull qwen3:8b
cp .env.example .env        # then edit the values (JWT_SECRET_KEY: openssl rand -hex 32)
uv sync                     # install dependencies into .venv
docker compose up -d --build
curl localhost:8000/health  # {"status":"ok","db":"ok"}
```

Interactive API docs: http://localhost:8000/docs

The first question after Ollama starts is slower: the model is loaded into memory then.

## Configuration

All settings are read from environment variables or `.env` (see `.env.example`).

| Variable                      | Default                  | Meaning                                        |
|-------------------------------|--------------------------|------------------------------------------------|
| `DATABASE_URL`                | –                        | SQLAlchemy URL of the PostgreSQL database      |
| `JWT_SECRET_KEY`              | –                        | Token signing key, at least 32 characters      |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30`                     | Token lifetime                                 |
| `MAX_UPLOAD_BYTES`            | `10485760`               | Largest accepted upload                        |
| `CHUNK_SIZE` / `CHUNK_OVERLAP`| `1000` / `150`           | Chunk length and overlap, in characters        |
| `OLLAMA_BASE_URL`             | `http://localhost:11434` | Ollama server                                  |
| `EMBEDDING_MODEL`             | `bge-m3`                 | Must produce 1024-dimensional vectors          |
| `MIN_SIMILARITY`              | `0.45`                   | Minimum cosine similarity of a passage         |
| `LLM_PROVIDER`                | `ollama`                 | Language model provider                        |
| `LLM_MODEL`                   | `qwen3:8b`               | Model that writes the answers                  |
| `LLM_TIMEOUT_SECONDS`         | `300`                    | Timeout of one answer                          |
| `LLM_CONTEXT_TOKENS`          | `8192`                   | Context window requested from the model        |
| `ASK_TOP_K`                   | `5`                      | Passages given to the model per question       |

## Tests

The tests run against a real PostgreSQL database (`<POSTGRES_DB>_test`, created on the first
start of the `db` container). Each test runs inside a transaction that is rolled back.
Embeddings and the language model are replaced by fakes, so the tests need neither Ollama nor
a model.

```bash
docker compose up -d db
uv run pytest
```

Static checks: [ruff](https://docs.astral.sh/ruff/) for linting and formatting,
[ty](https://docs.astral.sh/ty/) for type checking. [GitHub Actions](.github/workflows/ci.yml)
runs them and the tests, against a pgvector service container, on every push and pull request.

```bash
uv run ruff check
uv run ruff format --check
uv run ty check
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
  services/      text extraction, chunking, embeddings, retrieval, prompting
  llm/           language model interface and providers (Ollama)
  routers/       HTTP endpoints grouped by feature
  main.py        FastAPI application
alembic/         database migrations
docker/          container init scripts
tests/           pytest suite
```

## License

[MIT](LICENSE)
