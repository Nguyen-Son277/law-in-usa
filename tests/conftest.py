from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from law_usa.config import get_settings
from law_usa.db.migrations import apply_migrations
from law_usa.db.pool import create_async_pool, create_sync_pool


def _ensure_test_database_exists(test_db_url: str) -> None:
    parsed = urlsplit(test_db_url)
    db_name = parsed.path.lstrip("/")
    if not db_name:
        raise ValueError(f"TEST_DATABASE_URL must specify a database name: {test_db_url}")
    if db_name == "law_in_usa":
        raise RuntimeError(
            "Refusing to run integration tests against live 'law_in_usa' database; "
            "use a dedicated test database such as 'law_in_usa_test'."
        )

    maintenance_url = urlunsplit(
        (parsed.scheme, parsed.netloc, "/postgres", parsed.query, parsed.fragment)
    )
    with psycopg.connect(maintenance_url, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s",
            (db_name,),
        ).fetchone()
        if exists is None:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))


@pytest.fixture(autouse=True)
def _isolate_firecrawl_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a developer's real FIRECRAWL_API_KEY in .env spend credits during tests."""
    monkeypatch.setenv("FIRECRAWL_API_KEY", "")
    monkeypatch.setenv("FIRECRAWL_API_BASE_URL", "https://api.firecrawl.dev")


@pytest.fixture(scope="session")
def test_database_url() -> str:
    url = os.getenv("TEST_DATABASE_URL") or get_settings().test_database_url
    _ensure_test_database_exists(url)
    apply_migrations(url)
    return url


@pytest.fixture(scope="session")
def sync_pool(test_database_url: str) -> Iterator[ConnectionPool]:
    pool = create_sync_pool(test_database_url, min_size=1, max_size=4)
    try:
        yield pool
    finally:
        pool.close()


@pytest.fixture
def clean_db(sync_pool: ConnectionPool) -> Iterator[None]:
    with sync_pool.connection() as conn:
        with conn.transaction():
            conn.execute(
                "TRUNCATE TABLE legal_documents, collection_runs, collection_checkpoints, "
                "embedding_config, embedding_jobs, firecrawl_config "
                "RESTART IDENTITY CASCADE"
            )
    yield


@pytest.fixture
async def async_pool(test_database_url: str) -> AsyncIterator[AsyncConnectionPool]:
    pool = create_async_pool(test_database_url, min_size=1, max_size=4)
    async with pool:
        yield pool
