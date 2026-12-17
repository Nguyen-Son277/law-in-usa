from __future__ import annotations

from datetime import date
from uuid import uuid4

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from law_usa.db.migrations import apply_migrations
from law_usa.db.repository import (
    AsyncLegalDocumentRepository,
    Checkpoint,
    LegalDocumentRepository,
)
from law_usa.models import DatePrecision, DocType, NormalizedLegalDocument


def _sample_doc(
    *,
    jurisdiction: str = "US-FED",
    doc_type: DocType = DocType.FEDERAL_LAW,
    canonical_id: str = "42-usc-1983",
    citation: str = "42 U.S.C. § 1983",
    title: str = "Civil action for deprivation of rights",
    content_text: str = "Every person who under color of statute deprives rights shall be liable.",
    docket_number: str | None = None,
) -> NormalizedLegalDocument:
    return NormalizedLegalDocument(
        jurisdiction=jurisdiction,
        doc_type=doc_type,
        doc_subtype="us_code" if doc_type == DocType.FEDERAL_LAW else "federal_court_opinion",
        canonical_id=canonical_id,
        citation=citation,
        docket_number=docket_number,
        title=title,
        effective_or_decision_date=date(2025, 2, 10),
        date_precision=DatePrecision.DAY,
        source_name="govinfo",
        source_url="https://www.govinfo.gov/app/details/USCODE-2023-title42",
        court_or_agency="U.S. Congress",
        parties=["Plaintiff A", "Defendant B"] if doc_type == DocType.CASE else [],
        content_text=content_text,
        raw_metadata={"title_num": 42},
    )


def test_schema_tables_constraints_and_indexes_exist(
    test_database_url: str, sync_pool: ConnectionPool, clean_db: None
) -> None:
    # Re-running migrations is idempotent
    newly_applied = apply_migrations(test_database_url)
    assert newly_applied == []

    with sync_pool.connection() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                """
            ).fetchall()
        }
        assert {
            "schema_migrations",
            "legal_documents",
            "collection_runs",
            "collection_checkpoints",
        }.issubset(tables)

        indexes = {
            row[0]
            for row in conn.execute(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'public' AND tablename = 'legal_documents'
                """
            ).fetchall()
        }
        expected_indexes = {
            "uq_legal_documents_identity",
            "idx_legal_docs_search_gin",
            "idx_legal_docs_citation_trgm",
            "idx_legal_docs_title_trgm",
            "idx_legal_docs_docket_trgm",
            "idx_legal_docs_jurisdiction_type_date",
            "idx_legal_docs_date_desc",
            "idx_legal_docs_citations_ref_gin",
            "idx_legal_docs_canonical_upper",
            "idx_legal_docs_citation_lower",
            "idx_legal_docs_docket_lower",
            "idx_legal_docs_doctype_date_desc",
        }
        assert expected_indexes.issubset(indexes)

        extensions = {
            row[0]
            for row in conn.execute("SELECT extname FROM pg_extension").fetchall()
        }
        assert "pg_trgm" in extensions

        # Check constraint enforcement on bad jurisdiction directly at SQL layer
        with pytest.raises(psycopg.errors.CheckViolation):
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO legal_documents (
                        jurisdiction, doc_type, doc_subtype, canonical_id, citation,
                        title, effective_or_decision_date, source_name, source_url,
                        content_text, content_hash
                    ) VALUES (
                        'INVALID', 'federal_law', 'us_code', 'id-1', '1 U.S.C. § 1',
                        'Title', '2025-01-01', 'govinfo', 'https://example.com',
                        'Body text', repeat('a', 64)
                    )
                    """
                )


def test_sync_repository_batch_dedup_idempotency_and_update(
    sync_pool: ConnectionPool, clean_db: None
) -> None:
    repo = LegalDocumentRepository(sync_pool)

    doc1_v1 = _sample_doc(canonical_id="doc-1", content_text="Initial statutory version.")
    doc1_v2_in_same_batch = _sample_doc(
        canonical_id="doc-1", content_text="Last occurrence wins in batch dedup."
    )
    doc2 = _sample_doc(
        jurisdiction="US-CA",
        doc_type=DocType.STATE_LAW,
        canonical_id="ca-reg-1",
        citation="Cal. Code Regs. Tit. 1, § 1",
        title="California Regulation",
        content_text="California substantive administrative rule text.",
    )

    # 1. Insert with duplicate canonical key inside same batch
    stats1 = repo.upsert_batch([doc1_v1, doc1_v2_in_same_batch, doc2])
    assert stats1.inserted == 2
    assert stats1.updated == 0
    assert stats1.unchanged == 0

    # Verify stored text came from last occurrence in batch
    with sync_pool.connection() as conn:
        row = conn.execute(
            "SELECT content_text, search_vector IS NOT NULL FROM legal_documents WHERE canonical_id = %s",
            ("doc-1",),
        ).fetchone()
        assert row is not None
        assert row[0] == "Last occurrence wins in batch dedup."
        assert row[1] is True

    # 2. Idempotent re-run -> 0 inserted, 0 updated, 2 unchanged
    stats2 = repo.upsert_batch([doc1_v2_in_same_batch, doc2])
    assert stats2.inserted == 0
    assert stats2.updated == 0
    assert stats2.unchanged == 2

    # 3. Hash-changed update on doc1 + unchanged doc2
    doc1_updated = _sample_doc(
        canonical_id="doc-1",
        content_text="Amended statutory text for section 1983.",
    )
    stats3 = repo.upsert_batch([doc1_updated, doc2])
    assert stats3.inserted == 0
    assert stats3.updated == 1
    assert stats3.unchanged == 1

    with sync_pool.connection() as conn:
        count = conn.execute("SELECT count(*) FROM legal_documents").fetchone()
        assert count is not None and count[0] == 2


def test_sync_runs_and_checkpoints(sync_pool: ConnectionPool, clean_db: None) -> None:
    repo = LegalDocumentRepository(sync_pool)
    run_id = uuid4()
    repo.create_run(run_id, {"scope": "all", "limit": 5})
    repo.finish_run(
        run_id,
        status="completed",
        stats={"inserted": 10},
        errors=[],
    )

    with sync_pool.connection() as conn:
        row = conn.execute(
            "SELECT status, finished_at IS NOT NULL, stats FROM collection_runs WHERE run_id = %s",
            (run_id,),
        ).fetchone()
        assert row is not None
        assert row[0] == "completed"
        assert row[1] is True
        assert row[2] == {"inserted": 10}

    assert repo.get_checkpoint("ecfr:title-1") is None
    repo.save_checkpoint(
        Checkpoint(
            source_key="ecfr:title-1",
            cursor_value="part-10",
            last_document_date=date(2025, 3, 1),
            records_ingested=42,
        )
    )
    cp = repo.get_checkpoint("ecfr:title-1")
    assert cp is not None
    assert cp.cursor_value == "part-10"
    assert cp.last_document_date == date(2025, 3, 1)
    assert cp.records_ingested == 42


async def test_async_repository_upsert_runs_and_checkpoints(
    async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    repo = AsyncLegalDocumentRepository(async_pool)
    case_doc = _sample_doc(
        jurisdiction="US-FED",
        doc_type=DocType.CASE,
        canonical_id="scotus-25-100",
        citation="609 U.S. 1106",
        docket_number="25-100",
        title="United States v. Example Corp.",
        content_text="Supreme Court opinion affirming judgment under 42 U.S.C. § 1983.",
    )

    stats1 = await repo.upsert_batch([case_doc])
    assert stats1.inserted == 1
    assert stats1.updated == 0
    assert stats1.unchanged == 0

    stats2 = await repo.upsert_batch([case_doc])
    assert stats2.inserted == 0
    assert stats2.updated == 0
    assert stats2.unchanged == 1

    # Multi-doc batch with in-batch duplicate, hash-changed update, and unchanged
    case_doc_updated = _sample_doc(
        jurisdiction="US-FED",
        doc_type=DocType.CASE,
        canonical_id="scotus-25-100",
        citation="609 U.S. 1106",
        docket_number="25-100",
        title="United States v. Example Corp.",
        content_text="Revised Supreme Court opinion affirming judgment under 42 U.S.C. § 1983.",
    )
    case_doc_2 = _sample_doc(
        jurisdiction="US-FED",
        doc_type=DocType.CASE,
        canonical_id="scotus-25-101",
        citation="609 U.S. 1120",
        docket_number="25-101",
        title="Smith v. United States",
        content_text="Opinion vacating and remanding for further proceedings.",
    )
    stats3 = await repo.upsert_batch([case_doc, case_doc_updated, case_doc_2])
    assert stats3.inserted == 1
    assert stats3.updated == 1
    assert stats3.unchanged == 0

    stats4 = await repo.upsert_batch([case_doc_updated, case_doc_2])
    assert stats4.inserted == 0
    assert stats4.updated == 0
    assert stats4.unchanged == 2

    run_id = uuid4()
    await repo.create_run(run_id, {"scope": "cases"})
    await repo.finish_run(run_id, "partial", {"inserted": 1}, [{"source": "scotus", "err": "timeout"}])

    cp = Checkpoint(
        source_key="scotus:25",
        cursor_value="25-100",
        last_document_date=date(2025, 2, 10),
        records_ingested=1,
    )
    await repo.save_checkpoint(cp)
    loaded = await repo.get_checkpoint("scotus:25")
    assert loaded is not None
    assert loaded.cursor_value == "25-100"
    assert loaded.records_ingested == 1
