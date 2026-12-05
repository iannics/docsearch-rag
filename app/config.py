from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables and the `.env` file.

    Environment variables take precedence over `.env`. Names are case-insensitive:
    `DATABASE_URL` populates `database_url`.
    """

    # extra="ignore": .env also holds variables meant for other services (POSTGRES_*).
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "docsearch-rag"
    database_url: str

    # JWT. The key signs the tokens: anyone who knows it can forge one.
    jwt_secret_key: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    # Documents
    max_upload_bytes: int = 10 * 1024 * 1024
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Ollama, running natively on the host (Docker on macOS has no access to the Apple GPU).
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    embedding_timeout_seconds: float = 120.0

    # Search: passages less similar than this (cosine similarity) are not returned.
    min_similarity: float = Field(default=0.45, ge=-1.0, le=1.0)

    # Question answering. Only providers registered in app/llm/__init__.py are accepted.
    llm_provider: Literal["ollama"] = "ollama"
    llm_model: str = "qwen3:8b"
    # Generous: the first request after a restart also loads the model into memory.
    llm_timeout_seconds: float = 300.0
    # Context window in tokens. Ollama truncates a longer prompt without reporting an error,
    # so it is set explicitly: ask_top_k passages of ~1000 characters fit with room to spare.
    llm_context_tokens: int = 8192
    # Passages given to the model as context for each question.
    ask_top_k: int = Field(default=5, ge=1, le=20)


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them; tests can call `get_settings.cache_clear()`."""
    return Settings()
