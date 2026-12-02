from functools import lru_cache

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


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them; tests can call `get_settings.cache_clear()`."""
    return Settings()
