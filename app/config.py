from functools import lru_cache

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


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them; tests can call `get_settings.cache_clear()`."""
    return Settings()
