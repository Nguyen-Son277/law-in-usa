from __future__ import annotations

import asyncio
import json
import time
from datetime import date
from typing import Any

import httpx
import pytest
import respx
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from law_usa.agents.on_demand_fetcher import OnDemandLegalFetcher
from law_usa.ai.analyst import LegalAnalystAgent
from law_usa.api.app import create_app
from law_usa.config import Settings
from law_usa.db.repository import LegalDocumentRepository
from law_usa.models import DatePrecision, DocType, NormalizedLegalDocument
from law_usa.retrieval.retriever import (
    AsyncLegalEvidenceRetriever,
    EvidenceQuery,
    LegalEvidenceRetriever,
    build_citation_lookup_sql,
)

# ---------------------------------------------------------------------------
# Helpers & Mock Payloads
# ---------------------------------------------------------------------------


def _make_doc(
    *,
    jurisdiction: str = "US-FED",
    doc_type: DocType = DocType.FEDERAL_LAW,
    doc_subtype: str = "us_code",
    canonical_id: str,
    citation: str,
    title: str,
    content_text: str,
    source_name: str = "govinfo",
    source_url: str = "https://www.govinfo.gov/app/details/USCODE-2024-title1",
    effective_or_decision_date: date = date(2024, 6, 1),
) -> NormalizedLegalDocument:
    return NormalizedLegalDocument(
        jurisdiction=jurisdiction,
        doc_type=doc_type,
        doc_subtype=doc_subtype,
        canonical_id=canonical_id,
        citation=citation,
        title=title,
        effective_or_decision_date=effective_or_decision_date,
        date_precision=DatePrecision.DAY,
        source_name=source_name,
        source_url=source_url,
        content_text=content_text,
    )


def _offline_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "llm_api_base_url": None,
        "llm_api_key": None,
        "llm_model": None,
        "embedding_api_base_url": None,
        "embedding_api_key": None,
        "embedding_model": None,
        "govinfo_api_key": "test-govinfo-key",
        "courtlistener_api_token": "test-cl-token",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _cornell_usc_html(title_num: int, section: str, heading: str, body: str) -> str:
    return f"""
    <html>
      <head><title>{title_num} U.S.C. § {section}</title></head>
      <body>
        <main id="content">
          <h1>{heading}</h1>
          <div class="tab-pane active">
            <div class="text">
              <p>{body}</p>
            </div>
          </div>
          <div class="notes">Effective Jan. 1, 2024.</div>
        </main>
      </body>
    </html>
    """


def _ecfr_titles_json() -> dict[str, Any]:
    return {
        "titles": [
            {
                "number": 17,
                "name": "Commodity and Securities Exchanges",
                "latest_amended_on": "2026-01-10",
                "latest_issue_date": "2026-01-15",
                "up_to_date_as_of": "2026-01-15",
                "reserved": False,
            },
            {
                "number": 29,
                "name": "Labor",
                "latest_amended_on": "2026-01-10",
                "latest_issue_date": "2026-01-15",
                "up_to_date_as_of": "2026-01-15",
                "reserved": False,
            },
        ]
    }


def _ecfr_section_xml(section: str, head: str, body: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<DLPSTEXTCLASS>
  <TEXT>
    <BODY>
      <DIV5 N="{section.split('.', 1)[0]}" TYPE="PART">
        <DIV8 N="§ {section}" TYPE="SECTION">
          <HEAD>{head}</HEAD>
          <P>{body}</P>
        </DIV8>
      </DIV5>
    </BODY>
  </TEXT>
</DLPSTEXTCLASS>"""


def _ecfr_part_1910_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<DLPSTEXTCLASS>
  <TEXT>
    <BODY>
      <DIV5 N="1910" TYPE="PART">
        <DIV8 N="§ 1910.1" TYPE="SECTION">
          <HEAD>§ 1910.1 Purpose and scope.</HEAD>
          <P>The provisions of this part contain occupational safety and health standards for general industry.</P>
        </DIV8>
        <DIV8 N="§ 1910.1200" TYPE="SECTION">
          <HEAD>§ 1910.1200 Hazard communication.</HEAD>
          <P>Chemical manufacturers and employers shall evaluate workplace hazards and maintain safety data sheets.</P>
        </DIV8>
      </DIV5>
    </BODY>
  </TEXT>
</DLPSTEXTCLASS>"""


class _SpyAsyncRetriever(AsyncLegalEvidenceRetriever):
    """Real PostgreSQL retriever that records every EvidenceQuery dispatched to search()."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        super().__init__(pool)
        self.search_queries: list[EvidenceQuery] = []

    async def search(self, query: EvidenceQuery):  # type: ignore[override]
        self.search_queries.append(query)
        return await super().search(query)


def _install_r3_mocks(router: respx.MockRouter) -> dict[str, respx.Route]:
    routes: dict[str, respx.Route] = {}

    routes["cornell_1983"] = router.get(
        "https://www.law.cornell.edu/uscode/text/42/1983"
    ).mock(
        return_value=httpx.Response(
            200,
            text=_cornell_usc_html(
                42,
                "1983",
                "42 U.S. Code § 1983 - Civil action for deprivation of rights",
                "Every person who, under color of any statute, ordinance, regulation, custom, or usage, "
                "of any State or Territory or the District of Columbia, subjects, or causes to be subjected, "
                "any citizen of the United States to the deprivation of any rights, privileges, or immunities "
                "secured by the Constitution and laws, shall be liable to the party injured in an action at law.",
            ),
        )
    )

    routes["cornell_1030"] = router.get(
        "https://www.law.cornell.edu/uscode/text/18/1030"
    ).mock(
        return_value=httpx.Response(
            200,
            text=_cornell_usc_html(
                18,
                "1030",
                "18 U.S. Code § 1030 - Fraud and related activity in connection with computers",
                "Whoever intentionally accesses a computer without authorization or exceeds authorized "
                "access, and thereby obtains information from any protected computer, shall be punished "
                "as provided in subsection (c) of this section.",
            ),
        )
    )

    routes["ecfr_titles"] = router.get(
        "https://www.ecfr.gov/api/versioner/v1/titles.json"
    ).mock(return_value=httpx.Response(200, json=_ecfr_titles_json()))

    routes["ecfr_10b5"] = router.get(
        "https://www.ecfr.gov/api/versioner/v1/full/2026-01-15/title-17.xml",
        params={"part": "240", "section": "240.10b-5"},
    ).mock(
        return_value=httpx.Response(
            200,
            text=_ecfr_section_xml(
                "240.10b-5",
                "§ 240.10b-5 Employment of manipulative and deceptive devices.",
                "It shall be unlawful for any person, directly or indirectly, by the use of any means "
                "or instrumentality of interstate commerce, to employ any device, scheme, or artifice "
                "to defraud in connection with the purchase or sale of any security.",
            ),
        )
    )

    routes["ecfr_1910"] = router.get(
        "https://www.ecfr.gov/api/versioner/v1/full/2026-01-15/title-29.xml",
        params={"part": "1910"},
    ).mock(return_value=httpx.Response(200, text=_ecfr_part_1910_xml()))

    def _courtlistener_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Token test-cl-token"
        assert "api_key=" not in str(request.url).lower()
        assert "token=" not in str(request.url).lower()
        q_val = request.url.params.get("q", "")
        if "1983" in q_val:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "cluster_id": 1001,
                            "caseName": "Monell v. Department of Social Services",
                            "citation": ["436 U.S. 658"],
                            "dateFiled": "1978-06-06",
                            "absolute_url": "/opinion/1001/monell/",
                            "court": "Supreme Court of the United States",
                            "snippet": "Municipalities are persons under 42 U.S.C. § 1983.",
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"results": []})

    def _govinfo_search_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Api-Key") == "test-govinfo-key"
        assert "api_key=" not in str(request.url).lower()
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "packageId": "USCOURTS-dcd-1_24-cv-00100",
                        "granuleId": "USCOURTS-dcd-1_24-cv-00100-0",
                        "title": "Sample Federal Court Decision",
                        "dateIssued": "2024-08-12",
                        "governmentAuthor": ["United States District Court"],
                        "teaser": "Federal court opinion analyzing the cited federal provision.",
                    }
                ]
            },
        )

    routes["courtlistener"] = router.get(
        "https://www.courtlistener.com/api/rest/v4/search/"
    ).mock(side_effect=_courtlistener_handler)
    routes["govinfo_search"] = router.post("https://api.govinfo.gov/search").mock(
        side_effect=_govinfo_search_handler
    )

    return routes


# ---------------------------------------------------------------------------
# R1 Integration: Jurisdiction & Sub-Query Enforcement + Fetcher Guard
# ---------------------------------------------------------------------------


def _seed_r1_corpus(sync_pool: ConnectionPool) -> None:
    repo = LegalDocumentRepository(sync_pool)
    repo.upsert_batch(
        [
            _make_doc(
                jurisdiction="US-FED",
                doc_type=DocType.FEDERAL_LAW,
                doc_subtype="us_code",
                canonical_id="42-usc-1983",
                citation="42 U.S.C. § 1983",
                title="Civil action for deprivation of rights",
                source_url="https://www.law.cornell.edu/uscode/text/42/1983",
                content_text=(
                    "Every person who under color of any statute deprives any citizen of rights "
                    "secured by the Constitution shall be liable in an action at law."
                ),
            ),
            _make_doc(
                jurisdiction="US-FED",
                doc_type=DocType.CASE,
                doc_subtype="scotus_opinion",
                canonical_id="scotus-609-us-1106",
                citation="609 U.S. 1106",
                title="Anderson v. Municipal Transit Authority",
                source_name="scotus",
                source_url="https://www.supremecourt.gov/opinions/25pdf/25-100.pdf",
                content_text=(
                    "Municipal liability for deprivation of constitutional rights under 42 U.S.C. § 1983."
                ),
            ),
            _make_doc(
                jurisdiction="US-CA",
                doc_type=DocType.STATE_LAW,
                doc_subtype="state_statute",
                canonical_id="ca-civil-rights",
                citation="Cal. Civ. Code § 52.1",
                title="California Tom Bane Civil Rights Act",
                source_name="open_us_law",
                source_url="https://california.public.law/codes/ca_civ_code_section_52.1",
                content_text="Every person who interferes with municipal or state rights under statute.",
            ),
            _make_doc(
                jurisdiction="US-NY",
                doc_type=DocType.STATE_LAW,
                doc_subtype="state_statute",
                canonical_id="ny-civil-rights",
                citation="N.Y. Civ. Rights Law § 79",
                title="New York Civil Rights Statute",
                source_name="open_us_law",
                source_url="https://www.nysenate.gov/legislation/laws/CVR/79",
                content_text="A person exercising statutory rights against municipal deprivation.",
            ),
            _make_doc(
                jurisdiction="US-TX",
                doc_type=DocType.STATE_LAW,
                doc_subtype="state_statute",
                canonical_id="tx-municipal-rights",
                citation="Tex. Civ. Prac. & Rem. Code § 101.021",
                title="Texas Municipal Tort Claims Statute",
                source_name="open_us_law",
                source_url="https://statutes.capitol.texas.gov/Docs/CP/htm/CP.101.htm",
                content_text="Liability of a person or municipal unit for deprivation of rights.",
            ),
        ]
    )


async def test_r1_federal_only_and_multi_jurisdiction_isolation(
    sync_pool: ConnectionPool,
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    _seed_r1_corpus(sync_pool)

    # 1) Federal-only query with use_llm=False
    spy_ret_det = _SpyAsyncRetriever(async_pool)
    agent_det = LegalAnalystAgent(spy_ret_det, settings=_offline_settings())
    brief_det = await agent_det.analyze(
        "Explain 42 U.S.C. § 1983 and municipal rights",
        use_llm=False,
    )
    assert brief_det.evidence_pack.entries
    assert all(e.doc_type != DocType.STATE_LAW for e in brief_det.evidence_pack.entries)
    assert all(e.jurisdiction == "US-FED" for e in brief_det.evidence_pack.entries)
    assert spy_ret_det.search_queries
    assert all(q.jurisdictions == ["US-FED"] for q in spy_ret_det.search_queries)

    # 2) Federal-only query with mocked LLM planner returning US-FED + secondary_queries
    spy_ret_llm = _SpyAsyncRetriever(async_pool)
    llm_settings = _offline_settings(
        llm_api_base_url="https://llm.test.local/v1",
        llm_api_key="sk-test-key",
        llm_model="test-model",
    )
    llm_calls = 0

    def _llm_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        if llm_calls == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "english_search_query": "42 U.S.C. § 1983 municipal rights",
                                        "secondary_queries": ["deprivation of rights"],
                                        "extracted_citations": ["42 U.S.C. § 1983"],
                                        "inferred_jurisdictions": ["US-FED"],
                                        "response_language": "en",
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Per [E1] (42 U.S.C. § 1983, Source: https://www.law.cornell.edu/uscode/text/42/1983), municipal liability applies."
                        }
                    }
                ]
            },
        )

    with respx.mock:
        respx.post("https://llm.test.local/v1/chat/completions").mock(
            side_effect=_llm_handler
        )
        agent_llm = LegalAnalystAgent(spy_ret_llm, settings=llm_settings)
        brief_llm = await agent_llm.analyze(
            "Explain 42 U.S.C. § 1983 and municipal rights",
            use_llm=True,
        )

    assert all(e.doc_type != DocType.STATE_LAW for e in brief_llm.evidence_pack.entries)
    assert any(q.q == "deprivation of rights" for q in spy_ret_llm.search_queries)
    assert all(q.jurisdictions == ["US-FED"] for q in spy_ret_llm.search_queries)

    # 3) Multi-jurisdiction ["US-FED", "US-CA"] never leaks US-NY or US-TX
    spy_ret_multi = _SpyAsyncRetriever(async_pool)
    agent_multi = LegalAnalystAgent(spy_ret_multi, settings=_offline_settings())
    brief_multi = await agent_multi.analyze(
        "statute rights person",
        jurisdictions=["US-FED", "US-CA"],
        use_llm=False,
    )
    assert {e.jurisdiction for e in brief_multi.evidence_pack.entries} <= {"US-FED", "US-CA"}
    assert "US-CA" in {e.jurisdiction for e in brief_multi.evidence_pack.entries}
    assert all(
        q.jurisdictions is not None and set(q.jurisdictions) <= {"US-FED", "US-CA"}
        for q in spy_ret_multi.search_queries
    )


async def test_r1_guard_does_not_fetch_federal_statute_for_state_or_case_only_queries(
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    retriever = AsyncLegalEvidenceRetriever(async_pool)
    agent = LegalAnalystAgent(retriever, settings=_offline_settings())

    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        # Even if 42 U.S.C. § 1983 is absent in DB, no external HTTP route should be called!
        cornell = router.get("https://www.law.cornell.edu/uscode/text/42/1983").mock(
            return_value=httpx.Response(200, text="should not be called")
        )
        await agent.analyze(
            "California remedies related to 42 U.S.C. § 1983",
            jurisdictions=["US-CA"],
            use_llm=False,
        )
        await agent.analyze(
            "Cases citing 42 U.S.C. § 1983",
            doc_types=[DocType.CASE],
            use_llm=False,
        )
        assert cornell.call_count == 0


# ---------------------------------------------------------------------------
# R2 Integration: Strict Citation Lookup & EXPLAIN Index Usage
# ---------------------------------------------------------------------------


def _seed_r2_corpus(sync_pool: ConnectionPool) -> None:
    repo = LegalDocumentRepository(sync_pool)
    docs = [
        _make_doc(
            canonical_id=f"1-usc-{i}",
            citation=f"1 U.S.C. § {i}",
            title=f"Rules of construction section {i}",
            content_text=f"General provision of Title 1 United States Code section {i}.",
        )
        for i in range(1, 6)
    ]
    docs.extend(
        [
            _make_doc(
                canonical_id="18-usc-1",
                citation="18 U.S.C. § 1",
                title="Title 18 general provision",
                content_text="Crimes and criminal procedure general section 1.",
            ),
            _make_doc(
                canonical_id="17-cfr-1-1",
                doc_subtype="cfr",
                citation="17 C.F.R. § 1.1",
                title="Commodity Futures Trading Commission definitions",
                source_name="ecfr",
                source_url="https://www.ecfr.gov/current/title-17/part-1/section-1.1",
                content_text="General definitions under Title 17 CFR section 1.1.",
            ),
            _make_doc(
                doc_type=DocType.CASE,
                doc_subtype="scotus_opinion",
                canonical_id="scotus-609-us-1106",
                citation="609 U.S. 1106",
                title="Supreme Court Case 609 U.S. 1106",
                source_name="scotus",
                source_url="https://www.supremecourt.gov/opinions/25pdf/609_1106.pdf",
                content_text="Opinion reported at 609 U.S. 1106.",
            ),
        ]
    )
    repo.upsert_batch(docs)


def test_r2_strict_citation_lookup_prevents_false_trigram_matches_and_uses_indexes(
    sync_pool: ConnectionPool,
    clean_db: None,
) -> None:
    _seed_r2_corpus(sync_pool)
    retriever = LegalEvidenceRetriever(sync_pool)

    absent_citations = [
        "42 U.S.C. § 1983",
        "18 U.S.C. § 1030",
        "17 C.F.R. § 240.10b-5",
    ]
    for cit in absent_citations:
        assert retriever.lookup_by_citation(cit) == []
        assert retriever.search(EvidenceQuery(citation=cit)).items == []
        assert retriever.search(EvidenceQuery(q=cit)).items == []

    # Seed 42 U.S.C. § 1983 and verify exact/variant matches vs neighboring section
    LegalDocumentRepository(sync_pool).upsert_batch(
        [
            _make_doc(
                canonical_id="uscode-42-sec-1983",
                citation="42 U.S.C. § 1983",
                title="Civil action for deprivation of rights",
                content_text="Every person who under color of statute deprives rights shall be liable.",
            )
        ]
    )
    assert [it.citation for it in retriever.lookup_by_citation("42 USC 1983")] == [
        "42 U.S.C. § 1983"
    ]
    assert [it.citation for it in retriever.lookup_by_citation("42 U.S.C. § 1983")] == [
        "42 U.S.C. § 1983"
    ]
    assert retriever.lookup_by_citation("42 U.S.C. § 1984") == []

    # Unstructured reporter citation still fuzzy-matches via pg_trgm
    fuzzy = retriever.lookup_by_citation("609 U.S 1106")
    assert len(fuzzy) >= 1
    assert fuzzy[0].citation == "609 U.S. 1106"

    # EXPLAIN plan check under enable_seqscan = off: zero Seq Scan
    with sync_pool.connection() as conn:
        conn.execute("ANALYZE legal_documents")
        with conn.transaction():
            conn.execute("SET LOCAL enable_seqscan = off")
            sql_cit, params_cit = build_citation_lookup_sql("42 U.S.C. § 1983", limit=10)
            plan = "\n".join(
                row[0] for row in conn.execute("EXPLAIN " + sql_cit, params_cit).fetchall()
            )
            assert "Seq Scan" not in plan
            assert "Index Scan" in plan or "Bitmap Index Scan" in plan


# ---------------------------------------------------------------------------
# R3 End-to-End: On-Demand Fetch, Persist, Official URLs, <50ms 2nd Query
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("citation", "route_key", "expected_url_prefix", "conversational_queries"),
    [
        (
            "42 U.S.C. § 1983",
            "cornell_1983",
            "https://www.law.cornell.edu/uscode/text/42/1983",
            ["Tell me what 42 U.S.C. § 1983 covers", "42 U.S.C. § 1983 là gì?"],
        ),
        (
            "18 U.S.C. § 1030",
            "cornell_1030",
            "https://www.law.cornell.edu/uscode/text/18/1030",
            ["Tell me what 18 U.S.C. § 1030 covers", "18 U.S.C. § 1030 là gì?"],
        ),
        (
            "17 C.F.R. § 240.10b-5",
            "ecfr_10b5",
            "https://www.ecfr.gov/current/title-17/part-240/section-240.10b-5",
            [
                "Tell me what 17 C.F.R. § 240.10b-5 covers",
                "17 C.F.R. § 240.10b-5 là gì?",
            ],
        ),
    ],
)
async def test_r3_on_demand_fetch_persists_and_second_query_resolves_under_50ms(
    async_pool: AsyncConnectionPool,
    clean_db: None,
    citation: str,
    route_key: str,
    expected_url_prefix: str,
    conversational_queries: list[str],
) -> None:
    retriever = AsyncLegalEvidenceRetriever(async_pool)
    settings = _offline_settings()

    with respx.mock(assert_all_mocked=False, assert_all_called=False) as router:
        routes = _install_r3_mocks(router)

        # Warm up DB pool once before latency-measured 2nd queries
        await retriever.lookup_by_citation(citation)

        # 1st query: absent in PostgreSQL -> fetches from official source, persists, returns verified links
        agent1 = LegalAnalystAgent(retriever, settings=settings)
        brief1 = await agent1.analyze(citation, use_llm=False)

        assert routes[route_key].call_count == 1
        assert brief1.evidence_pack.entries
        assert all(e.doc_type != DocType.STATE_LAW for e in brief1.evidence_pack.entries)
        primary_entries = [
            e
            for e in brief1.evidence_pack.entries
            if e.doc_type == DocType.FEDERAL_LAW and e.citation == citation
        ]
        assert primary_entries
        assert primary_entries[0].source_url.startswith(expected_url_prefix)
        assert expected_url_prefix in brief1.conclusion

        # Persisted in PostgreSQL with citations_referenced populated post-normalization
        persisted = await retriever.lookup_by_citation(
            citation, jurisdiction="US-FED", include_full_text=True
        )
        assert any(
            it.doc_type == DocType.FEDERAL_LAW and it.citation == citation
            for it in persisted
        )
        assert any(
            it.doc_type == DocType.CASE
            and citation in (it.provenance.get("citations_referenced") or [])
            for it in persisted
        )

        # Snapshot HTTP call counts across all mocked external routes
        calls_before_second = {name: r.call_count for name, r in routes.items()}

        # 2nd+ queries (exact + conversational EN & VI): ZERO HTTP calls & < 50ms from PostgreSQL
        for followup_q in [citation, *conversational_queries]:
            agent_next = LegalAnalystAgent(retriever, settings=settings)
            brief_next = await agent_next.analyze(followup_q, use_llm=False)

            assert {name: r.call_count for name, r in routes.items()} == calls_before_second
            assert any(
                e.doc_type == DocType.FEDERAL_LAW
                and e.citation == citation
                and e.source_url.startswith(expected_url_prefix)
                for e in brief_next.evidence_pack.entries
            )
            assert expected_url_prefix in brief_next.conclusion
            assert brief_next.timing.retrieval_ms < 50.0
            assert brief_next.timing.total_ms < 50.0


async def test_r3_cfr_part_fetch_single_flight_resilience_and_fastapi_e2e(
    async_pool: AsyncConnectionPool,
    clean_db: None,
) -> None:
    retriever = AsyncLegalEvidenceRetriever(async_pool)
    settings = _offline_settings()

    with respx.mock(assert_all_mocked=False, assert_all_called=False) as router:
        routes = _install_r3_mocks(router)

        # 1) 29 C.F.R. Part 1910 via OnDemandLegalFetcher
        fetcher = OnDemandLegalFetcher(retriever, settings=settings)
        part_res1 = await fetcher.resolve_or_fetch("29 C.F.R. Part 1910")
        assert part_res1.fetched_from_source is True
        assert part_res1.primary_items
        assert any(
            "https://www.ecfr.gov/current/title-29/part-1910" in u
            for u in part_res1.official_urls
        )

        calls_after_part = {name: r.call_count for name, r in routes.items()}
        t0 = time.perf_counter()
        part_res2 = await fetcher.resolve_or_fetch("29 C.F.R. Part 1910")
        part_ms = (time.perf_counter() - t0) * 1000.0
        assert part_res2.fetched_from_source is False
        assert {name: r.call_count for name, r in routes.items()} == calls_after_part
        assert part_ms < 50.0

        # 2) Loop-safe single-flight deduplication across two separate LegalAnalystAgent instances
        a1 = LegalAnalystAgent(retriever, settings=settings)
        a2 = LegalAnalystAgent(retriever, settings=settings)
        b1, b2 = await asyncio.gather(
            a1.analyze("42 U.S.C. § 1983", use_llm=False),
            a2.analyze("42 U.S.C. § 1983", use_llm=False),
        )
        assert routes["cornell_1983"].call_count == 1
        assert b1.evidence_pack.entries and b2.evidence_pack.entries

        # 3) Upstream 503/timeout degrades gracefully & is NOT negative-cached
        flaky_route = router.get(
            "https://www.law.cornell.edu/uscode/text/42/1981"
        ).mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(503),
                httpx.Response(
                    200,
                    text=_cornell_usc_html(
                        42,
                        "1981",
                        "42 U.S. Code § 1981 - Equal rights under the law",
                        "All persons within the jurisdiction of the United States shall have the same right.",
                    ),
                ),
            ]
        )
        router.get("https://www.govinfo.gov/sitemap/USCODE_sitemap_index.xml").mock(
            return_value=httpx.Response(503)
        )
        b_fail = await LegalAnalystAgent(retriever, settings=settings).analyze(
            "42 U.S.C. § 1981", use_llm=False
        )
        assert b_fail.evidence_pack.packed_count == 0
        b_recover = await LegalAnalystAgent(retriever, settings=settings).analyze(
            "42 U.S.C. § 1981", use_llm=False
        )
        assert flaky_route.call_count == 3
        assert any(
            e.citation == "42 U.S.C. § 1981" for e in b_recover.evidence_pack.entries
        )

        # 4) Confirmed 404 negative cache
        miss_route = router.get(
            "https://www.law.cornell.edu/uscode/text/99/9999"
        ).mock(return_value=httpx.Response(404))
        router.get("https://www.govinfo.gov/sitemap/USCODE_sitemap_index.xml").mock(
            return_value=httpx.Response(404)
        )
        await fetcher.resolve_or_fetch("99 U.S.C. § 9999")
        count_after_404 = miss_route.call_count
        await fetcher.resolve_or_fetch("99 U.S.C. § 9999")
        assert miss_route.call_count == count_after_404

        # 5) FastAPI POST /v1/ai/analyze end-to-end (1st fetch vs 2nd DB-only <50ms)
        app = create_app(settings=settings, async_pool=async_pool)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            r1 = await client.post(
                "/v1/ai/analyze",
                json={"question": "18 U.S.C. § 1030", "use_llm": False},
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert routes["cornell_1030"].call_count == 1
            assert any(
                e["citation"] == "18 U.S.C. § 1030"
                and e["source_url"].startswith(
                    "https://www.law.cornell.edu/uscode/text/18/1030"
                )
                for e in body1["evidence_pack"]["entries"]
            )
            assert (
                "https://www.law.cornell.edu/uscode/text/18/1030"
                in body1["conclusion"]
            )

            calls_before_api_2 = {name: r.call_count for name, r in routes.items()}
            r2 = await client.post(
                "/v1/ai/analyze",
                json={"question": "18 U.S.C. § 1030 là gì?", "use_llm": False},
            )
            assert r2.status_code == 200
            body2 = r2.json()
            assert {name: r.call_count for name, r in routes.items()} == calls_before_api_2
            assert body2["timing"]["retrieval_ms"] < 50.0
            assert body2["timing"]["total_ms"] < 50.0
            assert all(
                e["doc_type"] != "state_law"
                for e in body2["evidence_pack"]["entries"]
            )
