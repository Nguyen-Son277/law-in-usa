from __future__ import annotations

import asyncio
import time
from datetime import date, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from psycopg_pool import AsyncConnectionPool, ConnectionPool
from pydantic import ValidationError

from law_usa.agents.normalizer import ValidationNormalizerAgent
from law_usa.agents.rate_limiter import DomainLimitConfig, DomainRateLimiter
from law_usa.api.app import create_app
from law_usa.config import Settings
from law_usa.db.repository import AsyncLegalDocumentRepository, LegalDocumentRepository
from law_usa.models import (
    US_STATE_CODES,
    DatePrecision,
    DocType,
    NormalizedLegalDocument,
    RawLegalRecord,
)
from law_usa.retrieval.retriever import (
    EvidenceQuery,
    LegalEvidenceRetriever,
    RetrievalTimeoutError,
    build_citation_lookup_sql,
    build_search_query_sql,
)


def _make_norm_doc(
    *,
    jurisdiction: str = "US-FED",
    doc_type: DocType = DocType.FEDERAL_LAW,
    doc_subtype: str = "us_code",
    canonical_id: str = "doc-1",
    citation: str = "42 U.S.C. § 1983",
    docket_number: str | None = None,
    title: str = "Civil action for deprivation of rights",
    effective_or_decision_date: date = date(2025, 2, 1),
    date_precision: DatePrecision = DatePrecision.DAY,
    content_text: str = "Every person who under color of statute deprives rights shall be liable.",
) -> NormalizedLegalDocument:
    return NormalizedLegalDocument(
        jurisdiction=jurisdiction,
        doc_type=doc_type,
        doc_subtype=doc_subtype,
        canonical_id=canonical_id,
        citation=citation,
        docket_number=docket_number,
        title=title,
        effective_or_decision_date=effective_or_decision_date,
        date_precision=date_precision,
        source_name="challenger_test",
        source_url="https://www.govinfo.gov/example",
        content_text=content_text,
    )


# ---------------------------------------------------------------------------
# 1. Normalization & Model Boundaries
# ---------------------------------------------------------------------------


def test_model_boundaries_nul_oversized_unicode_and_state_validation() -> None:
    assert len(US_STATE_CODES) == 50
    for invalid_jur in ("US-DC", "US-XX", "US-PR", "US-GU", "DC", "CA", "US-12"):
        with pytest.raises(ValidationError):
            _make_norm_doc(jurisdiction=invalid_jur)

    for state_code in sorted(US_STATE_CODES):
        doc = _make_norm_doc(jurisdiction=f"US-{state_code}", doc_type=DocType.STATE_LAW)
        assert doc.jurisdiction == f"US-{state_code}"

    # Empty / whitespace / NUL-only required fields must be rejected
    for bad_text in ("", "   ", "\t\n\x00  "):
        with pytest.raises(ValidationError):
            _make_norm_doc(content_text=bad_text)
        with pytest.raises(ValidationError):
            _make_norm_doc(title=bad_text)
        with pytest.raises(ValidationError):
            _make_norm_doc(citation=bad_text)
        with pytest.raises(ValidationError):
            _make_norm_doc(canonical_id=bad_text)

    # Oversized canonical_id (>200), citation (>256), docket_number (>128), NULs, unicode/emoji
    long_id = "⚖️-id-" + ("§" * 220)
    long_citation = "Cal.\x00 Civ. Code § " + ("1798." * 65)
    long_docket = "25-\x00" + ("D" * 140)
    doc = NormalizedLegalDocument(
        jurisdiction="US-CA",
        doc_type=DocType.STATE_LAW,
        doc_subtype="state_statute",
        canonical_id=long_id,
        citation=long_citation,
        docket_number=long_docket,
        title="Unicode ⚖️ — Section § 1\x00 (Privacy)",
        effective_or_decision_date=date(2025, 1, 15),
        date_precision=DatePrecision.DAY,
        source_name="challenger\x00_source",
        source_url="https://example.gov/ca/1",
        parties=["Plaintiff 🏛️\x00", "   ", "Defendant § Co."],
        content_text="Substantive 🏛️ legal\x00 text with punctuation: — § ¶ ©.",
        raw_metadata={"k\x00ey": "val\x00ue", "nested": [{"inner\x00": "x\x00y"}]},
    )

    assert len(doc.canonical_id) <= 256
    assert len(doc.canonical_id) == 217  # 200 prefix + '-' + 16 hex digest
    assert len(doc.citation) <= 256
    assert doc.citation.endswith("...")
    assert len(doc.docket_number or "") <= 128
    assert (doc.docket_number or "").endswith("...")
    assert "full_citation" in doc.raw_metadata
    assert "full_docket_number" in doc.raw_metadata
    for field_val in (
        doc.title,
        doc.citation,
        doc.docket_number or "",
        doc.content_text,
        doc.source_name,
        str(doc.raw_metadata),
    ):
        assert "\x00" not in field_val
    assert doc.parties == ["Plaintiff 🏛️", "Defendant § Co."]


# ---------------------------------------------------------------------------
# 2. Retrieval & API Edge Cases (against law_in_usa_test)
# ---------------------------------------------------------------------------


def _seed_edge_case_docs(sync_pool: ConnectionPool) -> list[NormalizedLegalDocument]:
    repo = LegalDocumentRepository(sync_pool)
    docs = [
        _make_norm_doc(
            jurisdiction="US-FED",
            doc_type=DocType.FEDERAL_LAW,
            doc_subtype="us_code",
            canonical_id="42-usc-1983",
            citation="42 U.S.C. § 1983",
            title="Civil action for deprivation of rights",
            effective_or_decision_date=date(2024, 6, 1),
            content_text=(
                "Every person who under color of statute deprives rights secured by "
                "the Constitution under 42 U.S.C. § 1983 shall be liable."
            ),
        ),
        _make_norm_doc(
            jurisdiction="US-FED",
            doc_type=DocType.CASE,
            doc_subtype="scotus_opinion",
            canonical_id="scotus-10-2026",
            citation="10/2026",
            docket_number="25-10/2026",
            title="Slash Citation Case ⚖️ — The And Of",
            effective_or_decision_date=date(2026, 2, 18),
            content_text=(
                "Opinion addressing docket 25-10/2026, due process, and remedies "
                "under 42 U.S.C. § 1983."
            ),
        ),
        _make_norm_doc(
            jurisdiction="US-CA",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="ca-1798-100",
            citation="Cal. Civ. Code § 1798.100",
            title="California Consumer Privacy Act",
            effective_or_decision_date=date(2025, 3, 1),
            content_text="Businesses collecting personal information must notify consumers.",
        ),
    ]
    stats = repo.upsert_batch(docs)
    assert stats.inserted == 3
    return docs


@pytest.mark.parametrize(
    "weird_q",
    [
        '"unbalanced quote',
        '"""',
        "OR AND -",
        "the and of",
        "---",
        "!!! ??? ***",
        "'; DROP TABLE legal_documents; --",
        'rights AND (due OR "civil action") -criminal',
        "emoji ⚖️🏛️ section §",
    ],
)
def test_retriever_handles_special_and_adversarial_queries(
    sync_pool: ConnectionPool, clean_db: None, weird_q: str
) -> None:
    _seed_edge_case_docs(sync_pool)
    retriever = LegalEvidenceRetriever(sync_pool)
    res = retriever.search(EvidenceQuery(q=weird_q, limit=10))
    assert res.count >= 0
    # Verify legal_documents table still intact
    with sync_pool.connection() as conn:
        row = conn.execute("SELECT count(*) FROM legal_documents").fetchone()
        assert row is not None and row[0] == 3


def test_api_edge_cases_pagination_citations_and_504_mapping(
    test_database_url: str, sync_pool: ConnectionPool, clean_db: None
) -> None:
    _seed_edge_case_docs(sync_pool)
    app = create_app(
        Settings(database_url=test_database_url, db_pool_min_size=1, db_pool_max_size=4)
    )

    with TestClient(app) as client:
        # CSV query parameters for both jurisdiction and doc_type
        r_csv_filters = client.get(
            "/v1/evidence/search",
            params={"jurisdiction": "US-FED,US-CA", "doc_type": "federal_law,case"},
        )
        assert r_csv_filters.status_code == 200
        assert r_csv_filters.json()["count"] == 2
        assert {
            item["doc_type"] for item in r_csv_filters.json()["items"]
        } == {"federal_law", "case"}

        # q="" behaves identically to q=None
        r_empty_q = client.get("/v1/evidence/search", params={"q": ""})
        r_none_q = client.get("/v1/evidence/search")
        assert r_empty_q.status_code == 200
        assert r_none_q.status_code == 200
        assert r_empty_q.json()["count"] == 3
        assert r_empty_q.json()["count"] == r_none_q.json()["count"]

        # POST q="" vs q=None
        r_post_empty = client.post("/v1/evidence/search", json={"q": ""})
        assert r_post_empty.status_code == 200
        assert r_post_empty.json()["query"]["q"] is None
        assert r_post_empty.json()["count"] == 3

        # Citation lookup with sections, slashes, and URL encoding
        for cit_path in (
            "/v1/evidence/citation/42%20U.S.C.%20%C2%A7%201983",
            "/v1/evidence/citation/42 U.S.C. § 1983",
        ):
            rc = client.get(cit_path)
            assert rc.status_code == 200
            assert rc.json()["count"] >= 2
            assert rc.json()["items"][0]["citation"] == "42 U.S.C. § 1983"

        for slash_path in (
            "/v1/evidence/citation/10/2026",
            "/v1/evidence/citation/10%2F2026",
        ):
            rs = client.get(slash_path)
            assert rs.status_code == 200
            assert rs.json()["count"] >= 1
            assert rs.json()["items"][0]["citation"] == "10/2026"

        # Whitespace-only citation -> 422
        assert client.get("/v1/evidence/citation/   ").status_code == 422

        # Pagination offset beyond total results
        r_offset = client.get("/v1/evidence/search", params={"offset": 100})
        assert r_offset.status_code == 200
        assert r_offset.json()["count"] == 0
        assert r_offset.json()["items"] == []

        # Limit & recency_weight boundary values
        assert (
            client.get(
                "/v1/evidence/search", params={"limit": 1, "recency_weight": 0.0}
            ).json()["count"]
            == 1
        )
        assert (
            client.get(
                "/v1/evidence/search", params={"limit": 100, "recency_weight": 2.0}
            ).status_code
            == 200
        )
        assert (
            client.get("/v1/evidence/search", params={"limit": 0}).status_code == 422
        )
        assert (
            client.get("/v1/evidence/search", params={"limit": 101}).status_code == 422
        )
        assert (
            client.get(
                "/v1/evidence/search", params={"recency_weight": -0.1}
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/v1/evidence/search", params={"recency_weight": 2.1}
            ).status_code
            == 422
        )

        # date_from > date_to -> 422
        r_bad_dates = client.get(
            "/v1/evidence/search",
            params={"date_from": "2026-01-01", "date_to": "2025-01-01"},
        )
        assert r_bad_dates.status_code == 422

        # Non-existent & invalid document_id
        assert client.get("/v1/evidence/documents/999999999").status_code == 404
        assert client.get("/v1/evidence/documents/0").status_code == 422
        assert client.get("/v1/evidence/documents/-5").status_code == 422

        # RetrievalTimeoutError -> HTTP 504 across all retrieval endpoints
        class _AlwaysTimeoutRetriever:
            async def search(self, query: Any) -> Any:
                raise RetrievalTimeoutError("search timed out after 400ms")

            async def lookup_by_citation(self, *args: Any, **kwargs: Any) -> Any:
                raise RetrievalTimeoutError("citation lookup timed out after 400ms")

            async def get_document(self, document_id: int) -> Any:
                raise RetrievalTimeoutError("document lookup timed out after 400ms")

            async def get_coverage_stats(self) -> Any:
                raise RetrievalTimeoutError("stats timed out after 400ms")

        orig = app.state.retriever
        app.state.retriever = _AlwaysTimeoutRetriever()
        try:
            assert client.post("/v1/evidence/search", json={"q": "rights"}).status_code == 504
            assert client.get("/v1/evidence/search", params={"q": "rights"}).status_code == 504
            assert client.get("/v1/evidence/citation/42%20U.S.C.%20%C2%A7%201983").status_code == 504
            assert client.get("/v1/evidence/documents/1").status_code == 504
            assert client.get("/v1/evidence/stats").status_code == 504
        finally:
            app.state.retriever = orig


# ---------------------------------------------------------------------------
# 3. Concurrency & Idempotency
# ---------------------------------------------------------------------------


async def test_concurrent_same_order_upsert_is_idempotent(
    async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    repo = AsyncLegalDocumentRepository(async_pool)
    batch = [
        _make_norm_doc(canonical_id=f"same-{i}", citation=f"42 U.S.C. § {i}")
        for i in range(15)
    ]
    res1, res2 = await asyncio.gather(
        repo.upsert_batch(batch), repo.upsert_batch(list(batch))
    )
    assert res1.inserted + res2.inserted == 15
    assert res1.updated == 0 and res2.updated == 0

    async with async_pool.connection() as conn:
        cur = await conn.execute("SELECT count(*) FROM legal_documents")
        row = await cur.fetchone()
        assert row is not None and row[0] == 15


async def test_concurrent_overlapping_upsert_different_key_order_no_deadlock(
    async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    """Regression: overlapping upsert_batch calls in opposite orders must not deadlock.

    Repo bug: _dedupe_batch preserves insertion order instead of sorting by
    (jurisdiction, doc_type, canonical_id), causing PostgreSQL DeadlockDetected
    when two concurrent batches overlap in reversed order.
    """
    repo = AsyncLegalDocumentRepository(async_pool)
    seed = [
        _make_norm_doc(
            canonical_id=f"overlap-{i}",
            citation=f"42 U.S.C. § {2000 + i}",
            content_text=f"Initial body {i}",
        )
        for i in range(20)
    ]
    await repo.upsert_batch(seed)

    batch_fwd = [
        _make_norm_doc(
            canonical_id=f"overlap-{i}",
            citation=f"42 U.S.C. § {2000 + i}",
            content_text=f"Updated fwd {i}",
        )
        for i in range(20)
    ]
    batch_rev = [
        _make_norm_doc(
            canonical_id=f"overlap-{i}",
            citation=f"42 U.S.C. § {2000 + i}",
            content_text=f"Updated rev {i}",
        )
        for i in reversed(range(20))
    ]

    # Must complete cleanly without raising psycopg.errors.DeadlockDetected
    await asyncio.gather(repo.upsert_batch(batch_fwd), repo.upsert_batch(batch_rev))


async def test_domain_rate_limiter_concurrency_and_non_blocking_isolation() -> None:
    limiter = DomainRateLimiter(
        domain_limits={
            "burst.example": DomainLimitConfig(
                rate_per_second=100.0, burst_capacity=10.0, max_concurrency=2
            ),
            "slow.example": DomainLimitConfig(
                rate_per_second=0.2, burst_capacity=1.0, max_concurrency=1
            ),
            "fast.example": DomainLimitConfig(
                rate_per_second=100.0, burst_capacity=5.0, max_concurrency=5
            ),
        }
    )

    active = 0
    max_active = 0

    async def burst_worker() -> None:
        nonlocal active, max_active
        async with limiter.limit("burst.example:443"):
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1

    await asyncio.gather(*(burst_worker() for _ in range(8)))
    assert max_active == 2

    # Exhaust slow.example burst and verify fast.example is not blocked while slow sleeps
    async with limiter.limit("slow.example"):
        pass

    async def slow_second() -> None:
        async with limiter.limit("slow.example"):
            pass

    slow_task = asyncio.create_task(slow_second())
    await asyncio.sleep(0.01)

    t0 = time.perf_counter()
    async with limiter.limit("fast.example"):
        pass
    fast_elapsed = time.perf_counter() - t0

    slow_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await slow_task

    assert fast_elapsed < 0.2


def test_validation_normalizer_mixed_batch_partial_invalid_isolation() -> None:
    normalizer = ValidationNormalizerAgent()
    records = [
        RawLegalRecord(
            jurisdiction="US-NY",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            raw_identifier="ny-1",
            citation="N.Y. Lab. Law § 1",
            title="Valid NY Record",
            effective_or_decision_date=date(2025, 1, 10),
            source_name="open_us_law",
            source_url="https://example.gov/ny/1",
            content_text="Valid New York labor statutory provisions.",
        ),
        RawLegalRecord(
            jurisdiction="US-DC",  # invalid: not one of 50 states
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            raw_identifier="dc-bad",
            citation="D.C. Code § 1-101",
            title="Invalid DC Jurisdiction",
            effective_or_decision_date=date(2025, 1, 10),
            source_name="test",
            source_url="https://example.gov/dc/1",
            content_text="Some text.",
        ),
        RawLegalRecord(
            jurisdiction="US-TX",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            raw_identifier="tx-empty",
            citation="Tex. Gov't Code § 1",
            title="Empty Content TX",
            effective_or_decision_date=None,
            source_name="test",
            source_url="https://example.gov/tx/1",
            content_text="   \x00  \n ",  # empty after NUL/whitespace strip
        ),
        RawLegalRecord(
            jurisdiction="US-NY",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            raw_identifier="ny-1",  # duplicate key -> overwrites earlier ny-1
            citation="N.Y. Lab. Law § 1",
            title="Valid NY Record Updated",
            effective_or_decision_date=None,
            source_name="open_us_law",
            source_url="https://example.gov/ny/1",
            content_text="Updated New York labor statutory provisions.",
            raw_metadata={"last_modified": "Wed, 30 Jul 2025 21:12:40 GMT"},
        ),
    ]

    result = normalizer.normalize_batch(records)
    assert len(result.documents) == 1
    assert result.documents[0].title == "Valid NY Record Updated"
    assert result.documents[0].effective_or_decision_date == date(2025, 7, 30)
    assert result.documents[0].date_precision == DatePrecision.ESTIMATED
    assert len(result.rejected) == 2
    assert {r["raw_identifier"] for r in result.rejected} == {"dc-bad", "tx-empty"}


# ---------------------------------------------------------------------------
# 4. PostgreSQL EXPLAIN Plan Checks (on law_in_usa_test)
# ---------------------------------------------------------------------------


def _seed_synthetic_rows(sync_pool: ConnectionPool, count: int = 500) -> None:
    repo = LegalDocumentRepository(sync_pool)
    docs: list[NormalizedLegalDocument] = []
    for i in range(count):
        jur = "US-FED" if i % 3 == 0 else ("US-CA" if i % 3 == 1 else "US-NY")
        dt = (
            DocType.CASE
            if i % 5 == 0
            else (DocType.FEDERAL_LAW if jur == "US-FED" else DocType.STATE_LAW)
        )
        docs.append(
            _make_norm_doc(
                jurisdiction=jur,
                doc_type=dt,
                doc_subtype="scotus_opinion" if dt == DocType.CASE else "us_code",
                canonical_id=f"synth-{i}",
                citation=f"{42 + (i % 10)} U.S.C. § {1000 + i}"
                if dt != DocType.CASE
                else f"609 U.S. {100 + i}",
                docket_number=f"25-{i}" if dt == DocType.CASE else None,
                title=f"Synthetic legal provision {i} regarding constitutional privacy",
                effective_or_decision_date=date(2024, 1, 1) + timedelta(days=i % 400),
                content_text=(
                    f"Detailed legal text for item {i} addressing due process and "
                    "statutory compliance."
                ),
            )
        )
    repo.upsert_batch(docs)
    with sync_pool.connection() as conn:
        conn.execute("ANALYZE legal_documents")


def test_explain_uses_gin_and_btree_indexes_for_search_queries(
    sync_pool: ConnectionPool, clean_db: None
) -> None:
    _seed_synthetic_rows(sync_pool, count=500)

    with sync_pool.connection() as conn:
        with conn.transaction():
            conn.execute("SET LOCAL enable_seqscan = off")

            sql_q, params_q = build_search_query_sql(
                EvidenceQuery(q="zxyrareterm999", limit=10)
            )
            plan_q = "\n".join(
                row[0] for row in conn.execute("EXPLAIN " + sql_q, params_q).fetchall()
            )
            assert "idx_legal_docs_search_gin" in plan_q
            assert "idx_legal_docs_citation_trgm" in plan_q
            assert "idx_legal_docs_title_trgm" in plan_q

            sql_jur, params_jur = build_search_query_sql(
                EvidenceQuery(
                    q=None,
                    jurisdictions=["US-CA"],
                    doc_types=[DocType.STATE_LAW],
                    limit=10,
                )
            )
            plan_jur = "\n".join(
                row[0]
                for row in conn.execute("EXPLAIN " + sql_jur, params_jur).fetchall()
            )
            assert "Seq Scan on legal_documents" not in plan_jur
            assert (
                "idx_legal_docs_jurisdiction_type_date" in plan_jur
                or "uq_legal_documents_identity" in plan_jur
            )


def test_explain_citation_lookup_uses_index_scan_not_seq_scan(
    sync_pool: ConnectionPool, clean_db: None
) -> None:
    """Regression: citation lookup and search(citation=...) must use indexes, not Seq Scan."""
    _seed_synthetic_rows(sync_pool, count=500)

    with sync_pool.connection() as conn:
        with conn.transaction():
            conn.execute("SET LOCAL enable_seqscan = off")
            sql_cit, params_cit = build_citation_lookup_sql("999 U.S. 9999", limit=10)
            plan_cit = "\n".join(
                row[0]
                for row in conn.execute("EXPLAIN " + sql_cit, params_cit).fetchall()
            )
            assert "Seq Scan on legal_documents" not in plan_cit
            assert "Bitmap Index Scan" in plan_cit or "Index Scan" in plan_cit

            sql_search_cit, params_search_cit = build_search_query_sql(
                EvidenceQuery(citation="999 U.S. 9999", limit=10)
            )
            plan_search_cit = "\n".join(
                row[0]
                for row in conn.execute(
                    "EXPLAIN " + sql_search_cit, params_search_cit
                ).fetchall()
            )
            assert "Seq Scan on legal_documents" not in plan_search_cit
            assert (
                "Bitmap Index Scan" in plan_search_cit
                or "Index Scan" in plan_search_cit
            )
