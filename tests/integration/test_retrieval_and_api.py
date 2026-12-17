from __future__ import annotations

from datetime import date
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import AsyncConnectionPool, ConnectionPool
from typer.testing import CliRunner

from law_usa.api.app import create_app
from law_usa.cli import app as cli_app
from law_usa.config import Settings, get_settings
from law_usa.db.repository import LegalDocumentRepository
from law_usa.models import DatePrecision, DocType, NormalizedLegalDocument
from law_usa.retrieval.retriever import (
    AsyncLegalEvidenceRetriever,
    EvidenceQuery,
    LegalEvidenceRetriever,
    RetrievalTimeoutError,
)


def _seed_sample_corpus(sync_pool: ConnectionPool) -> list[NormalizedLegalDocument]:
    repo = LegalDocumentRepository(sync_pool)
    docs = [
        NormalizedLegalDocument(
            jurisdiction="US-FED",
            doc_type=DocType.FEDERAL_LAW,
            doc_subtype="us_code",
            canonical_id="42-usc-1983",
            citation="42 U.S.C. § 1983",
            title="Civil action for deprivation of rights",
            effective_or_decision_date=date(2024, 6, 1),
            date_precision=DatePrecision.DAY,
            source_name="govinfo",
            source_url="https://www.govinfo.gov/content/pkg/USCODE-2023-title42/html/USCODE-2023-title42-chap21-sec1983.htm",
            court_or_agency="U.S. Congress",
            summary="Provides a federal civil remedy for deprivation of constitutional rights under color of state law.",
            content_text=(
                "Every person who, under color of any statute, ordinance, regulation, custom, or usage, "
                "of any State or Territory or the District of Columbia, subjects, or causes to be subjected, "
                "any citizen of the United States to the deprivation of any rights, privileges, or immunities "
                "secured by the Constitution and laws, shall be liable to the party injured in an action at law."
            ),
            raw_metadata={"title_num": 42, "section": "1983"},
        ),
        NormalizedLegalDocument(
            jurisdiction="US-FED",
            doc_type=DocType.FEDERAL_LAW,
            doc_subtype="cfr",
            canonical_id="17-cfr-240-10b-5",
            citation="17 C.F.R. § 240.10b-5",
            title="Employment of manipulative and deceptive devices",
            effective_or_decision_date=date(2025, 1, 15),
            date_precision=DatePrecision.DAY,
            source_name="ecfr",
            source_url="https://www.ecfr.gov/current/title-17/section-240.10b-5",
            court_or_agency="Securities and Exchange Commission",
            content_text=(
                "It shall be unlawful for any person, directly or indirectly, by the use of any means or "
                "instrumentality of interstate commerce, to employ any device, scheme, or artifice to defraud "
                "in connection with the purchase or sale of any security."
            ),
        ),
        NormalizedLegalDocument(
            jurisdiction="US-CA",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="ca-civ-1798-100",
            citation="Cal. Civ. Code § 1798.100",
            title="California Consumer Privacy Act General Duties",
            effective_or_decision_date=date(2025, 3, 1),
            date_precision=DatePrecision.DAY,
            source_name="public_law",
            source_url="https://california.public.law/codes/ca_civ_code_section_1798.100",
            content_text=(
                "A business that controls the collection of a consumer's personal information shall, at or "
                "before the point of collection, inform consumers of the categories of personal information "
                "to be collected and the purposes for which the categories are used."
            ),
        ),
        NormalizedLegalDocument(
            jurisdiction="US-CA",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_regulation",
            canonical_id="ca-ccr-1-1",
            citation="Cal. Code Regs. Tit. 1, § 1",
            title="California Administrative Procedure Rulemaking Scope",
            effective_or_decision_date=date(2025, 1, 1),
            date_precision=DatePrecision.ESTIMATED,
            source_name="cornell_lii",
            source_url="https://www.law.cornell.edu/regulations/california/1-CCR-Sec-1",
            content_text=(
                "These regulations govern the submission of administrative notices, rulemaking files, "
                "and emergency regulatory actions to the Office of Administrative Law."
            ),
        ),
        NormalizedLegalDocument(
            jurisdiction="US-NY",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_regulation",
            canonical_id="ny-nycrr-1-1",
            citation="1 NYCRR § 1.1",
            title="New York Agriculture and Markets Administrative Standards",
            effective_or_decision_date=date(2024, 11, 20),
            date_precision=DatePrecision.MONTH,
            source_name="cornell_lii",
            source_url="https://www.law.cornell.edu/regulations/new-york/1-NYCRR-1.1",
            content_text=(
                "Official administrative inspection and compliance procedures governing agricultural "
                "commodities and licensing within the State of New York."
            ),
        ),
        NormalizedLegalDocument(
            jurisdiction="US-FED",
            doc_type=DocType.CASE,
            doc_subtype="scotus_opinion",
            canonical_id="scotus-25-100",
            citation="609 U.S. 1106",
            docket_number="25-100",
            title="Anderson v. Municipal Transit Authority",
            effective_or_decision_date=date(2026, 2, 18),
            date_precision=DatePrecision.DAY,
            source_name="scotus",
            source_url="https://www.supremecourt.gov/opinions/25pdf/25-100_abc1.pdf",
            court_or_agency="Supreme Court of the United States",
            parties=["Anderson", "Municipal Transit Authority"],
            content_text=(
                "We granted certiorari to resolve whether a municipal transit authority may be sued "
                "for deprivation of constitutional due process rights under 42 U.S.C. § 1983. "
                "The judgment of the Court of Appeals is affirmed."
            ),
        ),
    ]
    stats = repo.upsert_batch(docs)
    assert stats.inserted == len(docs)

    run_id = uuid4()
    repo.create_run(run_id, {"scope": "all", "limit_per_source": 5})
    repo.finish_run(run_id, "completed", {"inserted": len(docs)}, [])
    return docs


def test_sync_retriever_search_citation_document_and_stats(
    sync_pool: ConnectionPool, clean_db: None
) -> None:
    _seed_sample_corpus(sync_pool)
    retriever = LegalEvidenceRetriever(sync_pool)

    # 1. Keyword search with ts_headline snippet and include_full_text=False
    res = retriever.search(
        EvidenceQuery(
            q="deprivation constitutional rights",
            jurisdictions=["US-FED"],
            include_full_text=False,
        )
    )
    assert res.count >= 2
    assert res.items[0].citation in {"42 U.S.C. § 1983", "609 U.S. 1106"}
    assert res.items[0].full_text is None
    assert "<b>" in res.items[0].snippet
    assert res.items[0].source_url.startswith("https://")
    assert res.items[0].provenance["content_hash"]

    # 2. Search without q (structured filter + recency ordering)
    ca_res = retriever.search(
        EvidenceQuery(
            q=None,
            jurisdictions=["US-CA"],
            doc_types=[DocType.STATE_LAW],
            include_full_text=True,
        )
    )
    assert ca_res.count == 2
    # Non-estimated 2025-03-01 ranks ahead of estimated 2025-01-01
    assert ca_res.items[0].citation == "Cal. Civ. Code § 1798.100"
    assert ca_res.items[0].full_text is not None
    assert "<b>" not in ca_res.items[0].snippet

    # 3. Exact & referenced citation lookup
    cited = retriever.lookup_by_citation("42 U.S.C. § 1983", limit=10)
    assert len(cited) >= 2
    assert cited[0].citation == "42 U.S.C. § 1983"
    assert any(item.citation == "609 U.S. 1106" for item in cited)

    # Docket lookup
    by_docket = retriever.lookup_by_citation("25-100")
    assert len(by_docket) == 1
    assert by_docket[0].docket_number == "25-100"

    # Fuzzy pg_trgm citation lookup
    fuzzy = retriever.lookup_by_citation("609 U.S 1106")
    assert len(fuzzy) >= 1
    assert fuzzy[0].citation == "609 U.S. 1106"

    # 4. Get document by ID
    doc = retriever.get_document(cited[0].evidence_id)
    assert doc is not None
    assert doc.citation == "42 U.S.C. § 1983"
    assert doc.full_text is not None
    assert retriever.get_document(999999) is None

    # 5. Coverage stats
    stats = retriever.get_coverage_stats()
    assert stats.total_documents == 6
    assert stats.by_doc_type == {"case": 1, "federal_law": 2, "state_law": 3}
    assert stats.by_jurisdiction == {"US-CA": 2, "US-FED": 3, "US-NY": 1}
    assert stats.states_represented == 2
    assert stats.total_states == 50
    assert len(stats.missing_states) == 48
    assert len(stats.latest_runs) == 1
    assert stats.latest_runs[0].status == "completed"


async def test_async_retriever(
    sync_pool: ConnectionPool, async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    _seed_sample_corpus(sync_pool)
    retriever = AsyncLegalEvidenceRetriever(async_pool)

    res = await retriever.search(EvidenceQuery(q="consumer personal information", limit=5))
    assert res.count >= 1
    assert res.items[0].jurisdiction == "US-CA"

    cited = await retriever.lookup_by_citation("17 C.F.R. § 240.10b-5")
    assert len(cited) == 1
    assert cited[0].doc_subtype == "cfr"

    doc = await retriever.get_document(cited[0].evidence_id)
    assert doc is not None
    assert doc.full_text is not None

    stats = await retriever.get_coverage_stats()
    assert stats.total_documents == 6


def test_fastapi_endpoints_with_lifespan_and_timeout_504(
    test_database_url: str, sync_pool: ConnectionPool, clean_db: None
) -> None:
    _seed_sample_corpus(sync_pool)
    app = create_app(Settings(database_url=test_database_url, db_pool_min_size=1, db_pool_max_size=3))

    with TestClient(app) as client:
        # /health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "database": "ok"}

        # POST /v1/evidence/search (with q)
        post_resp = client.post(
            "/v1/evidence/search",
            json={
                "q": "deprivation rights",
                "jurisdictions": ["US-FED"],
                "doc_types": ["federal_law", "case"],
                "limit": 10,
            },
        )
        assert post_resp.status_code == 200
        post_data = post_resp.json()
        assert post_data["count"] >= 2
        assert post_data["items"][0]["source_url"].startswith("https://")
        doc_id = post_data["items"][0]["evidence_id"]

        # POST /v1/evidence/search (without q)
        no_q_resp = client.post(
            "/v1/evidence/search",
            json={"jurisdictions": ["US-NY"], "limit": 5},
        )
        assert no_q_resp.status_code == 200
        assert no_q_resp.json()["count"] == 1
        assert no_q_resp.json()["items"][0]["citation"] == "1 NYCRR § 1.1"

        # GET /v1/evidence/search
        get_resp = client.get(
            "/v1/evidence/search",
            params={"q": "consumer privacy", "jurisdiction": "US-CA", "doc_type": "state_law"},
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["items"][0]["citation"] == "Cal. Civ. Code § 1798.100"

        # GET /v1/evidence/search with CSV doc_type and jurisdiction
        csv_resp = client.get(
            "/v1/evidence/search",
            params={
                "q": "deprivation rights",
                "jurisdiction": "US-FED,US-CA",
                "doc_type": "federal_law,case",
            },
        )
        assert csv_resp.status_code == 200
        assert csv_resp.json()["count"] >= 2
        assert all(
            item["doc_type"] in {"federal_law", "case"}
            for item in csv_resp.json()["items"]
        )

        # GET /v1/evidence/search with invalid CSV doc_type -> HTTP 422
        bad_doc_type_resp = client.get(
            "/v1/evidence/search",
            params={"doc_type": "federal_law,invalid_type"},
        )
        assert bad_doc_type_resp.status_code == 422

        # GET /v1/evidence/citation/{citation}
        cite_resp = client.get("/v1/evidence/citation/42 U.S.C. § 1983")
        assert cite_resp.status_code == 200
        assert cite_resp.json()["count"] >= 2
        assert cite_resp.json()["items"][0]["citation"] == "42 U.S.C. § 1983"

        # GET /v1/evidence/documents/{document_id}
        doc_resp = client.get(f"/v1/evidence/documents/{doc_id}")
        assert doc_resp.status_code == 200
        assert doc_resp.json()["full_text"] is not None

        missing_resp = client.get("/v1/evidence/documents/999999")
        assert missing_resp.status_code == 404

        # GET /v1/evidence/stats
        stats_resp = client.get("/v1/evidence/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["total_documents"] == 6
        assert stats_resp.json()["states_represented"] == 2

        # RetrievalTimeoutError -> HTTP 504
        class _TimeoutRetriever:
            async def search(self, query: EvidenceQuery) -> None:
                raise RetrievalTimeoutError("Evidence search exceeded 400ms statement_timeout")

        original_retriever = app.state.retriever
        app.state.retriever = _TimeoutRetriever()
        try:
            timeout_resp = client.post("/v1/evidence/search", json={"q": "rights"})
            assert timeout_resp.status_code == 504
            assert "400ms" in timeout_resp.json()["detail"]
        finally:
            app.state.retriever = original_retriever


def test_fastapi_lazy_init_without_lifespan(
    test_database_url: str, sync_pool: ConnectionPool, clean_db: None
) -> None:
    _seed_sample_corpus(sync_pool)
    app = create_app(Settings(database_url=test_database_url, db_pool_min_size=1, db_pool_max_size=2))
    # Bare TestClient without `with` does not run FastAPI lifespan
    client = TestClient(app)
    resp = client.get("/v1/evidence/stats")
    assert resp.status_code == 200
    assert resp.json()["total_documents"] == 6


async def test_fastapi_with_injected_async_pool(
    sync_pool: ConnectionPool, async_pool: AsyncConnectionPool, clean_db: None
) -> None:
    _seed_sample_corpus(sync_pool)
    app = create_app(async_pool=async_pool)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post("/v1/evidence/search", json={"q": "deprivation rights", "limit": 5})
        assert resp.status_code == 200
        assert resp.json()["count"] >= 1
        stats_resp = await client.get("/v1/evidence/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["total_documents"] == 6


def test_cli_search_and_stats(
    test_database_url: str,
    sync_pool: ConnectionPool,
    clean_db: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_sample_corpus(sync_pool)
    monkeypatch.setenv("DATABASE_URL", test_database_url)
    get_settings.cache_clear()
    try:
        runner = CliRunner()
        search_res = runner.invoke(
            cli_app,
            ["search", "civil rights", "--jurisdiction", "US-FED", "--json"],
        )
        assert search_res.exit_code == 0, search_res.output
        assert "42 U.S.C." in search_res.output

        stats_res = runner.invoke(cli_app, ["stats", "--json"])
        assert stats_res.exit_code == 0, stats_res.output
        assert '"total_documents": 6' in stats_res.output
        assert '"states_represented": 2' in stats_res.output
    finally:
        get_settings.cache_clear()
