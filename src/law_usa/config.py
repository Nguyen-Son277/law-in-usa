from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    postgres_port: int = 5433
    postgres_db: str = "law_in_usa"
    postgres_user: str = "law_usa"
    postgres_password: str = "law_usa_dev"

    database_url: str = "postgresql://law_usa:law_usa_dev@localhost:5433/law_in_usa"
    test_database_url: str = "postgresql://law_usa:law_usa_dev@localhost:5433/law_in_usa_test"

    migrations_dir: Path | None = None
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10

    http_timeout_seconds: float = 30.0
    http_max_retries: int = 3

    govinfo_api_key: str | None = None
    courtlistener_api_token: str | None = None
    openstates_api_key: str | None = None

    # External OpenAI-compatible Embedding Provider (fallback when DB embedding_config is empty)
    embedding_api_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    embedding_batch_size: int = 32
    embedding_timeout_seconds: float = 60.0

    # Optional OpenAI-compatible Chat LLM for LegalAnalystAgent synthesis
    llm_api_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_timeout_seconds: float = 90.0

    # Optional Firecrawl instant legal web search fallback (Cloud or self-hosted).
    # DB firecrawl_config (editable at /settings) takes precedence when it holds a key/URL.
    firecrawl_enabled: bool = True
    firecrawl_api_base_url: str = "https://api.firecrawl.dev"
    firecrawl_api_key: str | None = None
    firecrawl_max_results: int = 3
    firecrawl_timeout_seconds: float = 20.0
    # Comma-separated hostnames; empty = built-in authoritative legal domain allow-list
    firecrawl_allowed_domains: str = ""

    # Optional admin token for non-localhost config updates
    admin_api_token: str | None = None
    # Optional second accepted X-Admin-Token (e.g. a rotatable token for bulk corpus sync),
    # so automation can be granted/revoked without changing the primary ADMIN_API_TOKEN.
    admin_api_token_secondary: str | None = None

    # Local dataset cache directory (e.g. Open US Law Parquet files)
    data_cache_dir: Path = Path("data/cache")

    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
