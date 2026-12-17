from __future__ import annotations

from pathlib import Path

import psycopg

from law_usa.config import get_settings


def resolve_migrations_dir(explicit: Path | None = None) -> Path:
    """Resolve the migrations directory independently of current working directory."""
    if explicit is not None:
        candidate = Path(explicit).resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"Migrations directory does not exist: {candidate}")
        return candidate

    settings_dir = get_settings().migrations_dir
    if settings_dir is not None:
        candidate = Path(settings_dir).resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"Configured migrations directory does not exist: {candidate}")
        return candidate

    candidate = Path(__file__).resolve().parents[3] / "migrations"
    if candidate.is_dir():
        return candidate

    cwd_candidate = Path.cwd() / "migrations"
    if cwd_candidate.is_dir():
        return cwd_candidate

    raise FileNotFoundError(
        f"Default migrations directory does not exist (checked {candidate} and {cwd_candidate})"
    )


def apply_migrations(database_url: str, migrations_dir: Path | None = None) -> list[str]:
    """Apply pending .sql migrations idempotently and return newly applied version filenames."""
    resolved_dir = resolve_migrations_dir(migrations_dir)
    sql_files = sorted(resolved_dir.glob("*.sql"))
    newly_applied: list[str] = []

    with psycopg.connect(database_url, autocommit=False) as conn:
        with conn.transaction():
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(64) PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )

        rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
        applied_versions = {row[0] for row in rows}

        for sql_file in sql_files:
            version = sql_file.name
            if version in applied_versions:
                continue
            sql_text = sql_file.read_text(encoding="utf-8")
            with conn.transaction():
                conn.execute(sql_text)
                conn.execute(
                    """
                    INSERT INTO schema_migrations (version)
                    VALUES (%s)
                    ON CONFLICT (version) DO NOTHING
                    """,
                    (version,),
                )
            newly_applied.append(version)

    return newly_applied
