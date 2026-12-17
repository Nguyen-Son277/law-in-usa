from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool, ConnectionPool
from pydantic import BaseModel

from law_usa.models import NormalizedLegalDocument


class UpsertStats(BaseModel):
    """Counts returned from an idempotent batch upsert."""

    inserted: int = 0
    updated: int = 0
    unchanged: int = 0


class Checkpoint(BaseModel):
    """Collection checkpoint persisted per source_key."""

    source_key: str
    cursor_value: str = ""
    last_document_date: date | None = None
    records_ingested: int = 0
    updated_at: datetime | None = None


_UPSERT_SQL = """
INSERT INTO legal_documents (
    jurisdiction,
    doc_type,
    doc_subtype,
    canonical_id,
    citation,
    docket_number,
    title,
    effective_or_decision_date,
    date_precision,
    source_name,
    source_url,
    court_or_agency,
    parties,
    summary,
    content_text,
    citations_referenced,
    raw_metadata,
    content_hash
) VALUES (
    %(jurisdiction)s,
    %(doc_type)s,
    %(doc_subtype)s,
    %(canonical_id)s,
    %(citation)s,
    %(docket_number)s,
    %(title)s,
    %(effective_or_decision_date)s,
    %(date_precision)s,
    %(source_name)s,
    %(source_url)s,
    %(court_or_agency)s,
    %(parties)s,
    %(summary)s,
    %(content_text)s,
    %(citations_referenced)s,
    %(raw_metadata)s,
    %(content_hash)s
)
ON CONFLICT (jurisdiction, doc_type, canonical_id) DO UPDATE SET
    doc_subtype = EXCLUDED.doc_subtype,
    citation = EXCLUDED.citation,
    docket_number = EXCLUDED.docket_number,
    title = EXCLUDED.title,
    effective_or_decision_date = EXCLUDED.effective_or_decision_date,
    date_precision = EXCLUDED.date_precision,
    source_name = EXCLUDED.source_name,
    source_url = EXCLUDED.source_url,
    court_or_agency = EXCLUDED.court_or_agency,
    parties = EXCLUDED.parties,
    summary = EXCLUDED.summary,
    content_text = EXCLUDED.content_text,
    citations_referenced = EXCLUDED.citations_referenced,
    raw_metadata = EXCLUDED.raw_metadata,
    content_hash = EXCLUDED.content_hash,
    updated_at = now()
WHERE legal_documents.content_hash IS DISTINCT FROM EXCLUDED.content_hash
RETURNING (xmax = 0) AS was_inserted
"""

_CREATE_RUN_SQL = """
INSERT INTO collection_runs (run_id, status, scope)
VALUES (%s, 'running', %s)
"""

_FINISH_RUN_SQL = """
UPDATE collection_runs
SET finished_at = now(),
    status = %s,
    stats = %s,
    errors = %s
WHERE run_id = %s
"""

_GET_CHECKPOINT_SQL = """
SELECT source_key, cursor_value, last_document_date, records_ingested, updated_at
FROM collection_checkpoints
WHERE source_key = %s
"""

_LIST_CHECKPOINTS_SQL = """
SELECT source_key, cursor_value, last_document_date, records_ingested, updated_at
FROM collection_checkpoints
WHERE source_key LIKE %s
ORDER BY source_key ASC
"""

_EXISTING_CANONICAL_IDS_SQL = """
SELECT canonical_id
FROM legal_documents
WHERE doc_type = %s
"""

_EXISTING_CANONICAL_IDS_BY_JUR_SQL = """
SELECT canonical_id
FROM legal_documents
WHERE jurisdiction = %s AND doc_type = %s
"""

_SAVE_CHECKPOINT_SQL = """
INSERT INTO collection_checkpoints (
    source_key,
    cursor_value,
    last_document_date,
    records_ingested,
    updated_at
) VALUES (%s, %s, %s, %s, now())
ON CONFLICT (source_key) DO UPDATE SET
    cursor_value = EXCLUDED.cursor_value,
    last_document_date = EXCLUDED.last_document_date,
    records_ingested = EXCLUDED.records_ingested,
    updated_at = now()
"""


def _dedupe_batch(docs: Sequence[NormalizedLegalDocument]) -> list[NormalizedLegalDocument]:
    """Deduplicate docs within a batch by (jurisdiction, doc_type, canonical_id), keeping last,
    and sort deterministically by key to avoid concurrent upsert deadlocks.
    """
    deduped: dict[tuple[str, str, str], NormalizedLegalDocument] = {}
    for doc in docs:
        deduped[(doc.jurisdiction, str(doc.doc_type), doc.canonical_id)] = doc
    return [deduped[key] for key in sorted(deduped)]


def _doc_to_params(doc: NormalizedLegalDocument) -> dict[str, Any]:
    return {
        "jurisdiction": doc.jurisdiction,
        "doc_type": str(doc.doc_type),
        "doc_subtype": doc.doc_subtype,
        "canonical_id": doc.canonical_id,
        "citation": doc.citation,
        "docket_number": doc.docket_number,
        "title": doc.title,
        "effective_or_decision_date": doc.effective_or_decision_date,
        "date_precision": str(doc.date_precision),
        "source_name": doc.source_name,
        "source_url": str(doc.source_url),
        "court_or_agency": doc.court_or_agency,
        "parties": Jsonb(doc.parties),
        "summary": doc.summary,
        "content_text": doc.content_text,
        "citations_referenced": list(doc.citations_referenced),
        "raw_metadata": Jsonb(doc.raw_metadata),
        "content_hash": doc.content_hash,
    }


def _row_to_checkpoint(row: tuple[Any, ...]) -> Checkpoint:
    return Checkpoint(
        source_key=row[0],
        cursor_value=row[1],
        last_document_date=row[2],
        records_ingested=row[3],
        updated_at=row[4],
    )


class LegalDocumentRepository:
    """Synchronous repository for legal_documents, collection_runs, and checkpoints."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def upsert_batch(self, docs: Sequence[NormalizedLegalDocument]) -> UpsertStats:
        deduped_batch = _dedupe_batch(docs)
        if not deduped_batch:
            return UpsertStats(inserted=0, updated=0, unchanged=0)

        params_list = [_doc_to_params(doc) for doc in deduped_batch]
        returned_rows: list[bool] = []

        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany(_UPSERT_SQL, params_list, returning=True)
                    while True:
                        if cur.description is not None:
                            for row in cur.fetchall():
                                returned_rows.append(bool(row[0]))
                        if not cur.nextset():
                            break

        inserted = sum(1 for was_inserted in returned_rows if was_inserted)
        updated = len(returned_rows) - inserted
        unchanged = len(deduped_batch) - len(returned_rows)
        return UpsertStats(inserted=inserted, updated=updated, unchanged=unchanged)

    def create_run(self, run_id: UUID, scope: dict[str, Any]) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(_CREATE_RUN_SQL, (run_id, Jsonb(scope)))

    def finish_run(
        self,
        run_id: UUID,
        status: str,
        stats: dict[str, Any],
        errors: list[dict[str, Any]],
    ) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    _FINISH_RUN_SQL,
                    (status, Jsonb(stats), Jsonb(errors), run_id),
                )

    def get_checkpoint(self, source_key: str) -> Checkpoint | None:
        with self._pool.connection() as conn:
            row = conn.execute(_GET_CHECKPOINT_SQL, (source_key,)).fetchone()
        return _row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self, prefix: str = "") -> dict[str, Checkpoint]:
        like_pattern = f"{prefix}%"
        with self._pool.connection() as conn:
            rows = conn.execute(_LIST_CHECKPOINTS_SQL, (like_pattern,)).fetchall()
        return {str(row[0]): _row_to_checkpoint(row) for row in rows}

    def get_existing_canonical_ids(
        self, *, doc_type: str, jurisdiction: str | None = None
    ) -> set[str]:
        with self._pool.connection() as conn:
            if jurisdiction is not None:
                rows = conn.execute(
                    _EXISTING_CANONICAL_IDS_BY_JUR_SQL, (jurisdiction, str(doc_type))
                ).fetchall()
            else:
                rows = conn.execute(
                    _EXISTING_CANONICAL_IDS_SQL, (str(doc_type),)
                ).fetchall()
        return {str(row[0]) for row in rows}

    def analyze_legal_documents(self) -> None:
        with self._pool.connection() as conn:
            conn.execute("ANALYZE legal_documents")

    def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    _SAVE_CHECKPOINT_SQL,
                    (
                        checkpoint.source_key,
                        checkpoint.cursor_value,
                        checkpoint.last_document_date,
                        checkpoint.records_ingested,
                    ),
                )


class AsyncLegalDocumentRepository:
    """Asynchronous repository for legal_documents, collection_runs, and checkpoints."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def upsert_batch(self, docs: Sequence[NormalizedLegalDocument]) -> UpsertStats:
        deduped_batch = _dedupe_batch(docs)
        if not deduped_batch:
            return UpsertStats(inserted=0, updated=0, unchanged=0)

        params_list = [_doc_to_params(doc) for doc in deduped_batch]
        returned_rows: list[bool] = []

        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.executemany(_UPSERT_SQL, params_list, returning=True)
                    while True:
                        if cur.description is not None:
                            rows = await cur.fetchall()
                            for row in rows:
                                returned_rows.append(bool(row[0]))
                        if not cur.nextset():
                            break

        inserted = sum(1 for was_inserted in returned_rows if was_inserted)
        updated = len(returned_rows) - inserted
        unchanged = len(deduped_batch) - len(returned_rows)
        return UpsertStats(inserted=inserted, updated=updated, unchanged=unchanged)

    async def create_run(self, run_id: UUID, scope: dict[str, Any]) -> None:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(_CREATE_RUN_SQL, (run_id, Jsonb(scope)))

    async def finish_run(
        self,
        run_id: UUID,
        status: str,
        stats: dict[str, Any],
        errors: list[dict[str, Any]],
    ) -> None:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    _FINISH_RUN_SQL,
                    (status, Jsonb(stats), Jsonb(errors), run_id),
                )

    async def get_checkpoint(self, source_key: str) -> Checkpoint | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(_GET_CHECKPOINT_SQL, (source_key,))
            row = await cur.fetchone()
        return _row_to_checkpoint(row) if row is not None else None

    async def list_checkpoints(self, prefix: str = "") -> dict[str, Checkpoint]:
        like_pattern = f"{prefix}%"
        async with self._pool.connection() as conn:
            cur = await conn.execute(_LIST_CHECKPOINTS_SQL, (like_pattern,))
            rows = await cur.fetchall()
        return {str(row[0]): _row_to_checkpoint(row) for row in rows}

    async def get_existing_canonical_ids(
        self, *, doc_type: str, jurisdiction: str | None = None
    ) -> set[str]:
        async with self._pool.connection() as conn:
            if jurisdiction is not None:
                cur = await conn.execute(
                    _EXISTING_CANONICAL_IDS_BY_JUR_SQL, (jurisdiction, str(doc_type))
                )
            else:
                cur = await conn.execute(
                    _EXISTING_CANONICAL_IDS_SQL, (str(doc_type),)
                )
            rows = await cur.fetchall()
        return {str(row[0]) for row in rows}

    async def analyze_legal_documents(self) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("ANALYZE legal_documents")

    async def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    _SAVE_CHECKPOINT_SQL,
                    (
                        checkpoint.source_key,
                        checkpoint.cursor_value,
                        checkpoint.last_document_date,
                        checkpoint.records_ingested,
                    ),
                )
