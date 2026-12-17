from __future__ import annotations

from psycopg_pool import AsyncConnectionPool, ConnectionPool


def create_sync_pool(
    database_url: str,
    min_size: int = 1,
    max_size: int = 10,
) -> ConnectionPool:
    """Create and open a synchronous psycopg ConnectionPool."""
    return ConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        open=True,
    )


def create_async_pool(
    database_url: str,
    min_size: int = 1,
    max_size: int = 10,
) -> AsyncConnectionPool:
    """Create an asynchronous psycopg AsyncConnectionPool (open via async context or await pool.open())."""
    return AsyncConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        open=False,
    )
