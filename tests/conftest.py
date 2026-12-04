import hashlib
from collections.abc import Iterator

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, make_url
from sqlalchemy.orm import Session

from alembic import command
from app.config import get_settings
from app.db import get_db
from app.main import app
from app.services.embeddings import EMBEDDING_DIM, get_embedder


class FakeEmbedder:
    """Deterministic one-hot vectors derived from a hash of the text: no model download."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        index = int(hashlib.sha256(text.encode()).hexdigest(), 16) % EMBEDDING_DIM
        vector = [0.0] * EMBEDDING_DIM
        vector[index] = 1.0
        return vector


@pytest.fixture(scope="session")
def engine() -> Iterator[Engine]:
    """Engine on the `<db>_test` database, migrated to the latest revision once per run."""
    url = make_url(get_settings().database_url)
    test_url = url.set(database=f"{url.database}_test").render_as_string(
        hide_password=False
    )

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.attributes["database_url"] = test_url
    command.upgrade(alembic_cfg, "head")

    engine = create_engine(test_url)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(engine: Engine) -> Iterator[Session]:
    """Session inside an outer transaction that is rolled back after each test.

    Commits made by the code under test become savepoints, so nothing reaches the database.
    """
    with engine.connect() as connection:
        transaction = connection.begin()
        session = Session(bind=connection, join_transaction_mode="create_savepoint")
        yield session
        session.close()
        transaction.rollback()


@pytest.fixture
def client(db_session: Session) -> Iterator[TestClient]:
    """HTTP client using the test session and the fake embedder."""
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_embedder] = FakeEmbedder
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
