from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

import httpx
import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool, ConnectionPool
from pydantic import BaseModel, Field

from law_usa.config import Settings, get_settings
from law_usa.embeddings.chunker import chunk_legal_document
from law_usa.embeddings.client import ExternalEmbeddingClient, ExternalEmbeddingError
from law_usa.embeddings.config_store import (
    EmbeddingConfigPublic,
    EmbeddingConfigStore,
    EmbeddingProviderConfig,
)
from law_usa.models import DocType, validate_jurisdiction

logger = logging.getLogger(__name__)

MAX_VECTOR_HNSW_DIM = 2000
MAX_HALFVEC_HNSW_DIM = 4000


def format_pgvector_literal(vec: Sequence[float]) -> str:
    """Format a validated finite float vector into a PostgreSQL pgvector literal string."""
    if not vec:
        raise ValueError("Vector must not be empty")
    parts: list[str] = []
    for v in vec:
        f = float(v)
        if not math.isfinite(f):
            raise ValueError("Vector contains non-finite value")
        parts.append(f"{f:.8g}")
    return "[" + ",".join(parts) + "]"


def vector_cast_type(dimensions: int) -> str:
    """Return vector(D) for D <= 2000, or halfvec(D) for 2000 < D <= 4000 (pgvector 0.8+)."""
    dim = int(dimensions)
    if dim < 64 or dim > MAX_HALFVEC_HNSW_DIM:
        raise ValueError(f"Unsupported embedding dimension {dim}: must be between 64 and 4000")
    if dim <= MAX_VECTOR_HNSW_DIM:
        return f"vector({dim})"
    return f"halfvec({dim})"


def vector_ops_class(dimensions: int) -> str:
    """Return the cosine distance operator class matching vector_cast_type(dimensions)."""
    return "vector_cosine_ops" if int(dimensions) <= MAX_VECTOR_HNSW_DIM else "halfvec_cosine_ops"


def hnsw_index_name(model_name: str, dimensions: int) -> str:
    """Deterministic valid PostgreSQL HNSW index name for (model_name, dimensions)."""
    digest = hashlib.sha1(f"{model_name}:{dimensions}".encode("utf-8")).hexdigest()[:10]
    return f"idx_chunks_hnsw_{digest}_{int(dimensions)}"


def _build_hnsw_index_sql(model_name: str, dimensions: int) -> str:
    idx_name = hnsw_index_name(model_name, dimensions)
    cast_type = vector_cast_type(dimensions)
    ops_cls = vector_ops_class(dimensions)
    escaped_model = model_name.replace("'", "''")
    return (
        f"CREATE INDEX IF NOT EXISTS {idx_name} "
        f"ON legal_document_chunks USING hnsw ((embedding::{cast_type}) {ops_cls}) "
        f"WITH (m = 16, ef_construction = 64) "
        f"WHERE embedding_model = '{escaped_model}' AND embedding_dim = {int(dimensions)}"
    )


def ensure_hnsw_index_sync(
    conn: psycopg.Connection[Any], model_name: str, dimensions: int
) -> str:
    """Create the partial expression HNSW index for (model_name, dimensions) if not present."""
    sql_stmt = _build_hnsw_index_sql(model_name, dimensions)
    conn.execute(sql_stmt)
    return hnsw_index_name(model_name, dimensions)


async def ensure_hnsw_index_async(
    conn: psycopg.AsyncConnection[Any], model_name: str, dimensions: int
) -> str:
    """Async version of ensure_hnsw_index_sync."""
    sql_stmt = _build_hnsw_index_sql(model_name, dimensions)
    await conn.execute(sql_stmt)
    return hnsw_index_name(model_name, dimensions)


class BackfillProgress(BaseModel):
    """Live in-memory progress of a running background backfill (served by /v1/embeddings/status)."""

    job_id: str | None = None
    status: str = "idle"
    priority_order: bool = True
    docs_processed: int = 0
    chunks_upserted: int = 0
    batches_failed: int = 0
    skipped_documents: int = 0
    current_tier: str | None = None
    last_error: str | None = None
    started_at: datetime | None = None
    updated_at: datetime | None = None


class EmbeddingJobSummary(BaseModel):
    """Recorded embedding backfill job summary."""

    job_id: str
    started_at: datetime
    finished_at: datetime | None = None
    status: str
    model_name: str
    embedding_dim: int | None = None
    docs_processed: int = 0
    chunks_upserted: int = 0
    errors: list[dict[str, Any]] = Field(default_factory=list)


class EmbeddingJobReport(BaseModel):
    """Result returned after running an embedding backfill pass."""

    job_id: UUID
    status: str
    model_name: str
    embedding_dim: int | None = None
    docs_processed: int = 0
    chunks_upserted: int = 0
    hnsw_index_name: str | None = None
    errors: list[dict[str, Any]] = Field(default_factory=list)


class EmbeddingStatusReport(BaseModel):
    """Overview of embedding coverage, active model, HNSW index, and recent jobs."""

    config: EmbeddingConfigPublic
    total_documents: int
    embedded_documents: int
    pending_documents: int
    total_chunks: int
    active_model: str = ""
    active_dimensions: int | None = None
    hnsw_index_name: str | None = None
    hnsw_index_exists: bool = False
    latest_jobs: list[EmbeddingJobSummary] = Field(default_factory=list)
    background_job: BackfillProgress | None = None


_CREATE_JOB_SQL = """
INSERT INTO embedding_jobs (job_id, status, model_name, embedding_dim)
VALUES (%s, 'running', %s, %s)
""".strip()

_FINISH_JOB_SQL = """
UPDATE embedding_jobs
SET finished_at = now(),
    status = %s,
    embedding_dim = %s,
    docs_processed = %s,
    chunks_upserted = %s,
    errors = %s
WHERE job_id = %s
""".strip()

_DELETE_STALE_CHUNKS_SQL = """
DELETE FROM legal_document_chunks
WHERE document_id = ANY(%(doc_ids)s)
  AND embedding_model = %(embedding_model)s
""".strip()

_INSERT_CHUNK_SQL = """
INSERT INTO legal_document_chunks (
    document_id,
    chunk_index,
    chunk_text,
    char_start,
    char_end,
    content_hash,
    embedding_model,
    embedding_dim,
    embedding
) VALUES (
    %(document_id)s,
    %(chunk_index)s,
    %(chunk_text)s,
    %(char_start)s,
    %(char_end)s,
    %(content_hash)s,
    %(embedding_model)s,
    %(embedding_dim)s,
    %(embedding)s::vector
)
ON CONFLICT (document_id, embedding_model, chunk_index) DO UPDATE SET
    chunk_text = EXCLUDED.chunk_text,
    char_start = EXCLUDED.char_start,
    char_end = EXCLUDED.char_end,
    content_hash = EXCLUDED.content_hash,
    embedding_dim = EXCLUDED.embedding_dim,
    embedding = EXCLUDED.embedding,
    updated_at = now()
""".strip()


_PRIORITY_ORDER_SQL = (
    "(CASE d.doc_type WHEN 'federal_law' THEN 0 WHEN 'case' THEN 1 ELSE 2 END) ASC, "
    "d.effective_or_decision_date DESC, d.id ASC"
)

_PROVIDER_WIDE_ERROR_RE = re.compile(
    r"HTTP (?:408|429|5\d\d)\b|transport error|failed after retries|timed? ?out",
    re.IGNORECASE,
)


def _is_provider_wide_error(exc: BaseException) -> bool:
    """True for rate-limit / server / network failures that are not caused by one document."""
    if isinstance(exc, (httpx.HTTPError, asyncio.TimeoutError, ConnectionError)):
        return True
    return bool(_PROVIDER_WIDE_ERROR_RE.search(str(exc)))


def _build_pending_docs_sql(
    *,
    jurisdictions: list[str] | None = None,
    doc_types: list[DocType] | None = None,
    priority_order: bool = False,
    document_ids: list[int] | None = None,
    exclude_ids: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Build the pending-docs query.

    ``priority_order`` embeds federal statutes/regulations first, then cases, then state law
    (newest first within each tier). Candidate ids are selected before detoasting content_text.
    ``exclude_ids`` adds ``d.id <> ALL(%(skip_ids)s)`` so permanently failing docs can be skipped.
    """
    conditions = [
        """NOT EXISTS (
            SELECT 1 FROM legal_document_chunks c
            WHERE c.document_id = d.id
              AND c.embedding_model = %(embedding_model)s
              AND c.content_hash = d.content_hash
        )"""
    ]
    params: dict[str, Any] = {}
    if jurisdictions:
        validated = [validate_jurisdiction(j) for j in jurisdictions]
        conditions.append("d.jurisdiction = ANY(%(jurisdictions)s)")
        params["jurisdictions"] = validated
    if doc_types:
        conditions.append("d.doc_type = ANY(%(doc_types)s)")
        params["doc_types"] = [str(dt) for dt in doc_types]
    if document_ids is not None:
        conditions.append("d.id = ANY(%(document_ids)s)")
        params["document_ids"] = [int(i) for i in document_ids]
    if exclude_ids:
        conditions.append("d.id <> ALL(%(skip_ids)s)")

    where_clause = " AND ".join(conditions)
    order_clause = _PRIORITY_ORDER_SQL if priority_order else "d.id ASC"
    sql_stmt = f"""
    WITH picked AS (
        SELECT d.id
        FROM legal_documents d
        WHERE {where_clause}
        ORDER BY {order_clause}
        LIMIT %(batch_limit)s
    )
    SELECT d.id, d.jurisdiction, d.citation, d.title, d.content_text, d.content_hash
    FROM picked p
    JOIN legal_documents d ON d.id = p.id
    ORDER BY {order_clause}
    """.strip()
    return sql_stmt, params


class EmbeddingIndexer:
    """Chunking, external embedding, pgvector persistence, and HNSW index manager."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        config_store: EmbeddingConfigStore | None = None,
        client: ExternalEmbeddingClient | None = None,
        max_chars_per_chunk: int = 1600,
        overlap_chars: int = 200,
        max_chunks_per_doc: int = 40,
    ) -> None:
        self._settings = settings or get_settings()
        self._config_store = config_store or EmbeddingConfigStore(self._settings)
        self._injected_client = client
        self._max_chars = max_chars_per_chunk
        self._overlap = overlap_chars
        self._max_chunks = max_chunks_per_doc

    def _resolve_client(self, config: EmbeddingProviderConfig) -> ExternalEmbeddingClient:
        if self._injected_client is not None:
            return self._injected_client
        return ExternalEmbeddingClient(config)

    async def get_status_async(self, pool: AsyncConnectionPool) -> EmbeddingStatusReport:
        config = await self._config_store.get_async(pool)
        active_model = config.model_name
        active_dim = config.dimensions

        async with pool.connection() as conn:
            total_docs = int(
                (await (await conn.execute("SELECT COUNT(*) FROM legal_documents")).fetchone())[0]  # type: ignore[index]
            )
            if active_model:
                row = await (
                    await conn.execute(
                        """
                        SELECT
                            COUNT(DISTINCT c.document_id)::bigint,
                            COUNT(*)::bigint,
                            MAX(c.embedding_dim)
                        FROM legal_document_chunks c
                        JOIN legal_documents d ON d.id = c.document_id
                        WHERE c.embedding_model = %s
                          AND c.content_hash = d.content_hash
                        """,
                        (active_model,),
                    )
                ).fetchone()
                embedded_docs = int(row[0]) if row and row[0] else 0
                total_chunks = int(row[1]) if row and row[1] else 0
                if active_dim is None and row and row[2] is not None:
                    active_dim = int(row[2])
            else:
                row = await (
                    await conn.execute(
                        """
                        SELECT
                            COUNT(DISTINCT document_id)::bigint,
                            COUNT(*)::bigint,
                            MAX(embedding_model),
                            MAX(embedding_dim)
                        FROM legal_document_chunks
                        """
                    )
                ).fetchone()
                embedded_docs = int(row[0]) if row and row[0] else 0
                total_chunks = int(row[1]) if row and row[1] else 0
                if row and row[2]:
                    active_model = str(row[2])
                if row and row[3]:
                    active_dim = int(row[3])

            idx_name: str | None = None
            idx_exists = False
            if active_model and active_dim is not None:
                idx_name = hnsw_index_name(active_model, active_dim)
                idx_row = await (
                    await conn.execute(
                        """
                        SELECT 1 FROM pg_indexes
                        WHERE schemaname = 'public'
                          AND tablename = 'legal_document_chunks'
                          AND indexname = %s
                        """,
                        (idx_name,),
                    )
                ).fetchone()
                idx_exists = idx_row is not None

            job_rows = await (
                await conn.execute(
                    """
                    SELECT job_id::text, started_at, finished_at, status, model_name,
                           embedding_dim, docs_processed, chunks_upserted, errors
                    FROM embedding_jobs
                    ORDER BY started_at DESC
                    LIMIT 10
                    """
                )
            ).fetchall()

        jobs = [
            EmbeddingJobSummary(
                job_id=str(r[0]),
                started_at=r[1],
                finished_at=r[2],
                status=str(r[3]),
                model_name=str(r[4]),
                embedding_dim=int(r[5]) if r[5] is not None else None,
                docs_processed=int(r[6]),
                chunks_upserted=int(r[7]),
                errors=list(r[8]) if r[8] is not None else [],
            )
            for r in job_rows
        ]
        return EmbeddingStatusReport(
            config=config.to_public(),
            total_documents=total_docs,
            embedded_documents=embedded_docs,
            pending_documents=max(0, total_docs - embedded_docs),
            total_chunks=total_chunks,
            active_model=active_model,
            active_dimensions=active_dim,
            hnsw_index_name=idx_name,
            hnsw_index_exists=idx_exists,
            latest_jobs=jobs,
        )

    def get_status_sync(self, pool: ConnectionPool) -> EmbeddingStatusReport:
        config = self._config_store.get_sync(pool)
        active_model = config.model_name
        active_dim = config.dimensions

        with pool.connection() as conn:
            total_docs = int(
                conn.execute("SELECT COUNT(*) FROM legal_documents").fetchone()[0]  # type: ignore[index]
            )
            if active_model:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(DISTINCT c.document_id)::bigint,
                        COUNT(*)::bigint,
                        MAX(c.embedding_dim)
                    FROM legal_document_chunks c
                    JOIN legal_documents d ON d.id = c.document_id
                    WHERE c.embedding_model = %s
                      AND c.content_hash = d.content_hash
                    """,
                    (active_model,),
                ).fetchone()
                embedded_docs = int(row[0]) if row and row[0] else 0
                total_chunks = int(row[1]) if row and row[1] else 0
                if active_dim is None and row and row[2] is not None:
                    active_dim = int(row[2])
            else:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(DISTINCT document_id)::bigint,
                        COUNT(*)::bigint,
                        MAX(embedding_model),
                        MAX(embedding_dim)
                    FROM legal_document_chunks
                    """
                ).fetchone()
                embedded_docs = int(row[0]) if row and row[0] else 0
                total_chunks = int(row[1]) if row and row[1] else 0
                if row and row[2]:
                    active_model = str(row[2])
                if row and row[3]:
                    active_dim = int(row[3])

            idx_name: str | None = None
            idx_exists = False
            if active_model and active_dim is not None:
                idx_name = hnsw_index_name(active_model, active_dim)
                idx_row = conn.execute(
                    """
                    SELECT 1 FROM pg_indexes
                    WHERE schemaname = 'public'
                      AND tablename = 'legal_document_chunks'
                      AND indexname = %s
                    """,
                    (idx_name,),
                ).fetchone()
                idx_exists = idx_row is not None

            job_rows = conn.execute(
                """
                SELECT job_id::text, started_at, finished_at, status, model_name,
                       embedding_dim, docs_processed, chunks_upserted, errors
                FROM embedding_jobs
                ORDER BY started_at DESC
                LIMIT 10
                """
            ).fetchall()

        jobs = [
            EmbeddingJobSummary(
                job_id=str(r[0]),
                started_at=r[1],
                finished_at=r[2],
                status=str(r[3]),
                model_name=str(r[4]),
                embedding_dim=int(r[5]) if r[5] is not None else None,
                docs_processed=int(r[6]),
                chunks_upserted=int(r[7]),
                errors=list(r[8]) if r[8] is not None else [],
            )
            for r in job_rows
        ]
        return EmbeddingStatusReport(
            config=config.to_public(),
            total_documents=total_docs,
            embedded_documents=embedded_docs,
            pending_documents=max(0, total_docs - embedded_docs),
            total_chunks=total_chunks,
            active_model=active_model,
            active_dimensions=active_dim,
            hnsw_index_name=idx_name,
            hnsw_index_exists=idx_exists,
            latest_jobs=jobs,
        )

    async def _embed_rows(
        self,
        client: ExternalEmbeddingClient,
        rows: Sequence[Sequence[Any]],
        *,
        model_name: str,
        concurrency: int,
    ) -> tuple[list[dict[str, Any]], list[int], int | None]:
        """Chunk rows and embed all chunk texts (optionally in concurrent slices)."""
        chunk_records: list[dict[str, Any]] = []
        batch_doc_ids: list[int] = []
        for row in rows:
            doc_id = int(row[0])
            batch_doc_ids.append(doc_id)
            doc_chunks = chunk_legal_document(
                jurisdiction=str(row[1]),
                citation=str(row[2]),
                title=str(row[3]),
                content_text=str(row[4]),
                max_chars=self._max_chars,
                overlap_chars=self._overlap,
                max_chunks=self._max_chunks,
            )
            for ch in doc_chunks:
                chunk_records.append(
                    {
                        "document_id": doc_id,
                        "chunk_index": ch.chunk_index,
                        "chunk_text": ch.chunk_text,
                        "char_start": ch.char_start,
                        "char_end": ch.char_end,
                        "content_hash": str(row[5]),
                        "embedding_model": model_name,
                    }
                )
        if not chunk_records:
            return [], batch_doc_ids, None

        texts = [rec["chunk_text"] for rec in chunk_records]
        slices = max(1, min(int(concurrency), 6, len(texts)))
        if slices == 1:
            vectors = await client.aembed_texts(texts)
        else:
            step = math.ceil(len(texts) / slices)
            parts = [texts[i : i + step] for i in range(0, len(texts), step)]
            results = await asyncio.gather(*(client.aembed_texts(part) for part in parts))
            vectors = [vec for part_vecs in results for vec in part_vecs]
        if len(vectors) != len(chunk_records):
            raise ExternalEmbeddingError(
                f"Embedding provider returned {len(vectors)} vectors for {len(chunk_records)} chunks"
            )
        detected_dim = len(vectors[0])
        for rec, vec in zip(chunk_records, vectors, strict=True):
            if len(vec) != detected_dim:
                raise ExternalEmbeddingError("Inconsistent embedding dimensions within batch")
            rec["embedding_dim"] = detected_dim
            rec["embedding"] = format_pgvector_literal(vec)
        return chunk_records, batch_doc_ids, detected_dim

    async def _store_chunks(
        self,
        pool: AsyncConnectionPool,
        chunk_records: list[dict[str, Any]],
        batch_doc_ids: list[int],
        model_name: str,
    ) -> None:
        async with pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    _DELETE_STALE_CHUNKS_SQL,
                    {"doc_ids": batch_doc_ids, "embedding_model": model_name},
                )
                async with conn.cursor() as cur:
                    await cur.executemany(_INSERT_CHUNK_SQL, chunk_records)

    async def backfill_async(
        self,
        pool: AsyncConnectionPool,
        *,
        limit: int = 0,
        doc_batch_size: int = 32,
        jurisdictions: list[str] | None = None,
        doc_types: list[DocType] | None = None,
        priority_order: bool = False,
        concurrency: int = 1,
        resilient: bool = False,
        max_consecutive_failures: int = 8,
        document_ids: list[int] | None = None,
        record_job: bool = True,
        progress: BackfillProgress | None = None,
        sleep: Any = None,
    ) -> EmbeddingJobReport:
        """Incrementally chunk and embed pending/updated documents into legal_document_chunks.

        - ``priority_order``: federal_law -> case -> state_law, newest first (resumable: the pending
          query always skips documents already embedded with the current content_hash).
        - ``concurrency``: number of concurrent embedding requests per batch (1..6).
        - ``resilient``: on provider errors, back off and retry instead of aborting; documents that
          fail on their own are skipped for the rest of the run; abort after
          ``max_consecutive_failures`` consecutive failed batches.
        - ``document_ids``: restrict to specific documents (used for post-fetch auto-embedding).
        """
        sleep_fn = sleep or asyncio.sleep
        config = await self._config_store.get_async(pool)
        client = self._resolve_client(config)
        effective_config = client.config
        if not effective_config.is_configured:
            raise ExternalEmbeddingError(
                "Embedding provider is not configured. Configure URL, API Key, and Model Name first."
            )

        job_id = uuid4()
        model_name = effective_config.model_name
        detected_dim: int | None = effective_config.dimensions
        docs_processed = 0
        chunks_upserted = 0
        errors: list[dict[str, Any]] = []
        created_idx: str | None = None
        skip_ids: set[int] = set()
        consecutive_failures = 0
        aborted = False

        def _touch_progress(**updates: Any) -> None:
            if progress is None:
                return
            for key, value in updates.items():
                setattr(progress, key, value)
            progress.docs_processed = docs_processed
            progress.chunks_upserted = chunks_upserted
            progress.skipped_documents = len(skip_ids)
            progress.updated_at = datetime.now(timezone.utc)

        _touch_progress(
            job_id=str(job_id),
            status="running",
            priority_order=priority_order,
            started_at=datetime.now(timezone.utc),
            batches_failed=0,
            last_error=None,
        )

        if record_job:
            async with pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(_CREATE_JOB_SQL, (job_id, model_name, detected_dim))

        pending_sql, base_params = _build_pending_docs_sql(
            jurisdictions=jurisdictions,
            doc_types=doc_types,
            priority_order=priority_order,
            document_ids=document_ids,
            exclude_ids=resilient,
        )

        async def _record_progress_row() -> None:
            if not record_job:
                return
            try:
                async with pool.connection() as conn:
                    async with conn.transaction():
                        await conn.execute(
                            "UPDATE embedding_jobs SET docs_processed = %s, chunks_upserted = %s, "
                            "embedding_dim = COALESCE(%s, embedding_dim) WHERE job_id = %s",
                            (docs_processed, chunks_upserted, detected_dim, job_id),
                        )
            except Exception as exc:  # progress bookkeeping must never stop the job
                logger.debug("Embedding job progress update failed: %s", exc)

        async def _after_success(n_docs: int, n_chunks: int, dim: int | None) -> None:
            nonlocal docs_processed, chunks_upserted, detected_dim, created_idx
            docs_processed += n_docs
            chunks_upserted += n_chunks
            if dim is not None:
                detected_dim = dim
            if effective_config.dimensions is None and detected_dim is not None:
                async with pool.connection() as conn:
                    async with conn.transaction():
                        await conn.execute(
                            "UPDATE embedding_config SET dimensions = %s, updated_at = now() "
                            "WHERE id = 1 AND dimensions IS NULL",
                            (detected_dim,),
                        )
            # Make sure the HNSW index exists early in long runs (no-op when present).
            if created_idx is None and detected_dim is not None and n_chunks > 0:
                try:
                    async with pool.connection() as conn:
                        async with conn.transaction():
                            created_idx = await ensure_hnsw_index_async(
                                conn, model_name, detected_dim
                            )
                except Exception as exc:
                    logger.warning("Deferred HNSW index creation: %s", exc)

        try:
            while True:
                if limit > 0 and docs_processed >= limit:
                    break
                fetch_size = (
                    min(doc_batch_size, limit - docs_processed) if limit > 0 else doc_batch_size
                )
                query_params = {
                    **base_params,
                    "embedding_model": model_name,
                    "batch_limit": fetch_size,
                }
                if resilient:
                    query_params["skip_ids"] = sorted(skip_ids)
                async with pool.connection() as conn:
                    cur = await conn.execute(pending_sql, query_params)
                    rows = await cur.fetchall()

                if not rows:
                    break

                if progress is not None:
                    tiers = {str(r[1]) for r in rows}
                    _touch_progress(
                        current_tier="US-FED" if tiers == {"US-FED"} else ",".join(sorted(tiers))[:120]
                    )

                try:
                    chunk_records, batch_doc_ids, dim = await self._embed_rows(
                        client, rows, model_name=model_name, concurrency=concurrency
                    )
                    if not chunk_records:
                        if resilient:
                            skip_ids.update(int(r[0]) for r in rows)
                            continue
                        break
                    await self._store_chunks(pool, chunk_records, batch_doc_ids, model_name)
                    await _after_success(len(rows), len(chunk_records), dim)
                    consecutive_failures = 0
                    _touch_progress()
                    await _record_progress_row()
                except Exception as exc:
                    if not resilient:
                        raise
                    consecutive_failures += 1
                    err_text = f"{type(exc).__name__}: {exc}"[:400]
                    if len(errors) < 50:
                        errors.append(
                            {
                                "error": err_text,
                                "first_document_id": int(rows[0][0]),
                                "batch_size": len(rows),
                            }
                        )
                    if progress is not None:
                        progress.batches_failed += 1
                    _touch_progress(last_error=err_text)
                    logger.warning(
                        "Embedding batch failed (%d consecutive): %s",
                        consecutive_failures,
                        err_text,
                    )
                    if consecutive_failures >= max_consecutive_failures:
                        aborted = True
                        break
                    await sleep_fn(min(5.0 * (2 ** min(consecutive_failures - 1, 5)), 120.0))
                    if (
                        consecutive_failures >= 2
                        and len(rows) > 1
                        and not _is_provider_wide_error(exc)
                    ):
                        # Isolate poison documents: embed one by one, skip the ones that fail.
                        # Not done for 429/5xx/transport errors: those hit every document, and
                        # isolating would wrongly skip whole batches during a provider outage.
                        any_ok = False
                        for row in rows:
                            try:
                                recs, ids, d = await self._embed_rows(
                                    client, [row], model_name=model_name, concurrency=1
                                )
                                if not recs:
                                    skip_ids.add(int(row[0]))
                                    continue
                                await self._store_chunks(pool, recs, ids, model_name)
                                await _after_success(1, len(recs), d)
                                any_ok = True
                            except Exception as one_exc:
                                skip_ids.add(int(row[0]))
                                logger.warning(
                                    "Skipping document %s after embedding failure: %s",
                                    row[0],
                                    one_exc,
                                )
                        if any_ok:
                            consecutive_failures = 0
                        _touch_progress()
                        await _record_progress_row()
                    continue

                # Guard against infinite loops if a filtered doc produced 0 chunks
                if len(rows) < fetch_size:
                    break

            if detected_dim is not None and chunks_upserted > 0:
                async with pool.connection() as conn:
                    async with conn.transaction():
                        created_idx = await ensure_hnsw_index_async(
                            conn, model_name, detected_dim
                        )
                    await conn.execute("ANALYZE legal_document_chunks")

            if aborted:
                status = "partial" if docs_processed > 0 else "failed"
            else:
                status = "completed" if not errors else "partial"
            if record_job:
                async with pool.connection() as conn:
                    async with conn.transaction():
                        await conn.execute(
                            _FINISH_JOB_SQL,
                            (
                                status,
                                detected_dim,
                                docs_processed,
                                chunks_upserted,
                                Jsonb(errors),
                                job_id,
                            ),
                        )
            _touch_progress(status=status)
            return EmbeddingJobReport(
                job_id=job_id,
                status=status,
                model_name=model_name,
                embedding_dim=detected_dim,
                docs_processed=docs_processed,
                chunks_upserted=chunks_upserted,
                hnsw_index_name=created_idx,
                errors=errors,
            )
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            errors.append({"error": "cancelled" if cancelled else str(exc)})
            final_status = "partial" if docs_processed > 0 else "failed"
            _touch_progress(status="cancelled" if cancelled else final_status, last_error=str(exc)[:400])
            if record_job:
                try:
                    async with pool.connection() as conn:
                        async with conn.transaction():
                            await conn.execute(
                                _FINISH_JOB_SQL,
                                (
                                    final_status,
                                    detected_dim,
                                    docs_processed,
                                    chunks_upserted,
                                    Jsonb(errors),
                                    job_id,
                                ),
                            )
                except BaseException:
                    logger.exception("Failed recording failed embedding job %s", job_id)
            raise

    async def embed_document_ids_async(
        self, pool: AsyncConnectionPool, document_ids: Sequence[int]
    ) -> EmbeddingJobReport | None:
        """Embed a handful of freshly fetched documents (Firecrawl / on-demand) without a job row."""
        ids = sorted({int(i) for i in document_ids if int(i) > 0})
        if not ids:
            return None
        config = await self._config_store.get_async(pool)
        if self._injected_client is None and not config.is_configured:
            return None
        return await self.backfill_async(
            pool,
            limit=len(ids),
            doc_batch_size=min(len(ids), 64),
            document_ids=ids,
            record_job=False,
        )
