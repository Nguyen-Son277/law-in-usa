from __future__ import annotations

from datetime import datetime
from typing import Literal
from urllib.parse import urlparse

from psycopg_pool import AsyncConnectionPool, ConnectionPool
from pydantic import BaseModel, Field, field_validator

from law_usa.config import Settings, get_settings

_GET_CONFIG_SQL = """
SELECT api_base_url, api_key, model_name, dimensions, batch_size, timeout_seconds, updated_at
FROM embedding_config
WHERE id = 1
""".strip()

_UPSERT_CONFIG_SQL = """
INSERT INTO embedding_config (
    id, api_base_url, api_key, model_name, dimensions, batch_size, timeout_seconds, updated_at
) VALUES (
    1, %(api_base_url)s, %(api_key)s, %(model_name)s, %(dimensions)s, %(batch_size)s, %(timeout_seconds)s, now()
)
ON CONFLICT (id) DO UPDATE SET
    api_base_url = EXCLUDED.api_base_url,
    api_key = EXCLUDED.api_key,
    model_name = EXCLUDED.model_name,
    dimensions = EXCLUDED.dimensions,
    batch_size = EXCLUDED.batch_size,
    timeout_seconds = EXCLUDED.timeout_seconds,
    updated_at = now()
RETURNING updated_at
""".strip()

_DELETE_CONFIG_SQL = "DELETE FROM embedding_config WHERE id = 1"


def normalize_embedding_endpoint_url(api_base_url: str) -> str:
    """Normalize a user-provided OpenAI-compatible base URL into a full /embeddings endpoint URL."""
    cleaned = api_base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("api_base_url must not be empty")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid embedding api_base_url '{api_base_url}': must start with http:// or https://"
        )
    if parsed.path.rstrip("/").endswith("/embeddings"):
        return cleaned
    return f"{cleaned}/embeddings"


def mask_api_key(api_key: str) -> str:
    """Return a safe masked representation of an API key for UI/API display."""
    cleaned = api_key.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


class EmbeddingConfigPublic(BaseModel):
    """Public-safe embedding provider configuration (API key always masked)."""

    api_base_url: str = ""
    endpoint_url: str = ""
    has_api_key: bool = False
    api_key_masked: str = ""
    model_name: str = ""
    dimensions: int | None = None
    batch_size: int = 32
    timeout_seconds: float = 60.0
    is_configured: bool = False
    source: Literal["database", "env", "unconfigured"] = "unconfigured"
    updated_at: datetime | None = None


class EmbeddingProviderConfig(BaseModel):
    """Runtime configuration for an external OpenAI-compatible embedding provider."""

    api_base_url: str = ""
    api_key: str = ""
    model_name: str = ""
    dimensions: int | None = Field(default=None, ge=64, le=4000)
    batch_size: int = Field(default=32, ge=1, le=256)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    source: Literal["database", "env", "unconfigured"] = "unconfigured"
    updated_at: datetime | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_base_url.strip() and self.model_name.strip())

    @property
    def endpoint_url(self) -> str:
        if not self.api_base_url.strip():
            return ""
        return normalize_embedding_endpoint_url(self.api_base_url)

    def to_public(self) -> EmbeddingConfigPublic:
        endpoint = ""
        if self.api_base_url.strip():
            try:
                endpoint = normalize_embedding_endpoint_url(self.api_base_url)
            except ValueError:
                endpoint = ""
        return EmbeddingConfigPublic(
            api_base_url=self.api_base_url,
            endpoint_url=endpoint,
            has_api_key=bool(self.api_key.strip()),
            api_key_masked=mask_api_key(self.api_key),
            model_name=self.model_name,
            dimensions=self.dimensions,
            batch_size=self.batch_size,
            timeout_seconds=self.timeout_seconds,
            is_configured=self.is_configured,
            source=self.source,
            updated_at=self.updated_at,
        )


class EmbeddingConfigUpdate(BaseModel):
    """Payload to create or update the external embedding provider configuration."""

    api_base_url: str
    api_key: str | None = None
    model_name: str
    dimensions: int | None = Field(default=None, ge=64, le=4000)
    batch_size: int = Field(default=32, ge=1, le=256)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)

    @field_validator("api_base_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        # Validate via normalization helper
        normalize_embedding_endpoint_url(cleaned)
        return cleaned

    @field_validator("model_name")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model_name must not be empty")
        if len(cleaned) > 128:
            raise ValueError("model_name must be <= 128 characters")
        return cleaned

    @field_validator("api_key", mode="before")
    @classmethod
    def _clean_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return str(value).strip()


def _config_from_env(settings: Settings) -> EmbeddingProviderConfig:
    base_url = (settings.embedding_api_base_url or "").strip().rstrip("/")
    model = (settings.embedding_model or "").strip()
    api_key = (settings.embedding_api_key or "").strip()
    if base_url and model:
        return EmbeddingProviderConfig(
            api_base_url=base_url,
            api_key=api_key,
            model_name=model,
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            timeout_seconds=settings.embedding_timeout_seconds,
            source="env",
        )
    return EmbeddingProviderConfig(
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
        source="unconfigured",
    )


def _row_to_config(row: tuple[object, ...]) -> EmbeddingProviderConfig:
    api_base_url = str(row[0] or "").strip().rstrip("/")
    api_key = str(row[1] or "").strip()
    model_name = str(row[2] or "").strip()
    dimensions = int(row[3]) if row[3] is not None else None
    batch_size = int(row[4]) if row[4] is not None else 32
    timeout_seconds = float(row[5]) if row[5] is not None else 60.0
    updated_at = row[6] if isinstance(row[6], datetime) else None
    is_db_set = bool(api_base_url and model_name)
    return EmbeddingProviderConfig(
        api_base_url=api_base_url,
        api_key=api_key,
        model_name=model_name,
        dimensions=dimensions,
        batch_size=batch_size,
        timeout_seconds=timeout_seconds,
        source="database" if is_db_set else "unconfigured",
        updated_at=updated_at,
    )


class EmbeddingConfigStore:
    """Sync/async store for embedding_config backed by PostgreSQL with .env fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def get_sync(
        self, pool: ConnectionPool, *, timeout_sql: str | None = None
    ) -> EmbeddingProviderConfig:
        try:
            with pool.connection() as conn:
                if timeout_sql:
                    with conn.transaction():
                        conn.execute(timeout_sql)
                        row = conn.execute(_GET_CONFIG_SQL).fetchone()
                else:
                    row = conn.execute(_GET_CONFIG_SQL).fetchone()
        except Exception:
            row = None
        if row is not None:
            cfg = _row_to_config(row)
            if cfg.is_configured:
                return cfg
        return _config_from_env(self._settings)

    async def get_async(
        self, pool: AsyncConnectionPool, *, timeout_sql: str | None = None
    ) -> EmbeddingProviderConfig:
        try:
            async with pool.connection() as conn:
                if timeout_sql:
                    async with conn.transaction():
                        await conn.execute(timeout_sql)
                        cur = await conn.execute(_GET_CONFIG_SQL)
                        row = await cur.fetchone()
                else:
                    cur = await conn.execute(_GET_CONFIG_SQL)
                    row = await cur.fetchone()
        except Exception:
            row = None
        if row is not None:
            cfg = _row_to_config(row)
            if cfg.is_configured:
                return cfg
        return _config_from_env(self._settings)

    def save_sync(
        self, pool: ConnectionPool, update: EmbeddingConfigUpdate
    ) -> EmbeddingProviderConfig:
        resolved_key = update.api_key
        if resolved_key is None:
            existing = self.get_sync(pool)
            resolved_key = existing.api_key

        params = {
            "api_base_url": update.api_base_url,
            "api_key": resolved_key or "",
            "model_name": update.model_name,
            "dimensions": update.dimensions,
            "batch_size": update.batch_size,
            "timeout_seconds": update.timeout_seconds,
        }
        with pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(_UPSERT_CONFIG_SQL, params).fetchone()
        updated_at = row[0] if row and isinstance(row[0], datetime) else None
        return EmbeddingProviderConfig(
            api_base_url=update.api_base_url,
            api_key=resolved_key or "",
            model_name=update.model_name,
            dimensions=update.dimensions,
            batch_size=update.batch_size,
            timeout_seconds=update.timeout_seconds,
            source="database",
            updated_at=updated_at,
        )

    async def save_async(
        self, pool: AsyncConnectionPool, update: EmbeddingConfigUpdate
    ) -> EmbeddingProviderConfig:
        resolved_key = update.api_key
        if resolved_key is None:
            existing = await self.get_async(pool)
            resolved_key = existing.api_key

        params = {
            "api_base_url": update.api_base_url,
            "api_key": resolved_key or "",
            "model_name": update.model_name,
            "dimensions": update.dimensions,
            "batch_size": update.batch_size,
            "timeout_seconds": update.timeout_seconds,
        }
        async with pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(_UPSERT_CONFIG_SQL, params)
                row = await cur.fetchone()
        updated_at = row[0] if row and isinstance(row[0], datetime) else None
        return EmbeddingProviderConfig(
            api_base_url=update.api_base_url,
            api_key=resolved_key or "",
            model_name=update.model_name,
            dimensions=update.dimensions,
            batch_size=update.batch_size,
            timeout_seconds=update.timeout_seconds,
            source="database",
            updated_at=updated_at,
        )

    def clear_sync(self, pool: ConnectionPool) -> None:
        with pool.connection() as conn:
            with conn.transaction():
                conn.execute(_DELETE_CONFIG_SQL)

    async def clear_async(self, pool: AsyncConnectionPool) -> None:
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(_DELETE_CONFIG_SQL)
