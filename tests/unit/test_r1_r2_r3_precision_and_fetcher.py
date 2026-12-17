from __future__ import annotations

import asyncio
import json
from datetime import date
from typing import Any

import httpx
import pytest
import respx

from law_usa.agents.on_demand_fetcher import (
    GOVINFO_HTML_WINDOW_BYTES,
    OnDemandFetchResult,
    OnDemandLegalFetcher,
    _slice_uscode_html_window,
)
from law_usa.ai.analyst import LegalAnalystAgent
from law_usa.ai.packer import EvidencePacker
from law_usa.config import Settings
from law_usa.models import (
    DatePrecision,
    DocType,
    NormalizedLegalDocument,
    extract_citations,
    parse_structured_federal_citation,
)
from law_usa.retrieval.retriever import (
    EvidenceItem,
    EvidenceQuery,
    EvidenceSearchResponse,
    SearchMode,
    build_citation_lookup_sql,
    build_search_query_sql,
)
from law_usa.sources.cornell_federal import parse_cornell_cfr_html, parse_cornell_usc_html
from law_usa.sources.http_client import ResilientHttpClient

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _make_evidence_item(
    *,
    evidence_id: int,
    jurisdiction: str = "US-FED",
    doc_type: DocType = DocType.FEDERAL_LAW,
    doc_subtype: str = "us_code",
    canonical_id: str = "uscode-42-sec-1983",
    citation: str = "42 U.S.C. § 1983",
    title: str = "Civil action for deprivation of rights",
    source_url: str = "https://www.law.cornell.edu/uscode/text/42/1983",
    snippet: str = "Every person who, under color of any statute...",
    full_text: str | None = None,
    retrieval_mode: str = "lexical",
    relevance_score: float = 0.9,
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        jurisdiction=jurisdiction,
        doc_type=doc_type,
        doc_subtype=doc_subtype,
        canonical_id=canonical_id,
        citation=citation,
        title=title,
        effective_or_decision_date=date(2024, 6, 1),
        date_precision=DatePrecision.DAY,
        source_name="test_source",
        source_url=source_url,
        summary=snippet,
        snippet=snippet,
        full_text=full_text,
        relevance_score=relevance_score,
        retrieval_mode=retrieval_mode,
    )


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


def _cornell_cfr_html(heading: str, body: str) -> str:
    return f"""
    <html>
      <body>
        <main id="content">
          <h1>{heading}</h1>
          <div class="section">
            <p>{body}</p>
          </div>
          <div class="notes">Effective Feb. 15, 2024.</div>
        </main>
      </body>
    </html>
    """


# ---------------------------------------------------------------------------
# R2: Structured Citation Parser, Extraction & Strict SQL Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_citation",
    [
        "42 U.S.C. is a statute",
        "42 U.S.C. section",
        "17 C.F.R. regulates securities",
        "609 U.S. 1106",
        "999 U.S. 9999",
        "Cal. Civ. Code § 1798.100",
        "25-100",
        "",
        "   \t\n  ",
    ],
)
def test_parse_structured_federal_citation_rejects_non_structured_and_prose(
    raw_citation: str,
) -> None:
    assert parse_structured_federal_citation(raw_citation) is None


@pytest.mark.parametrize(
    (
        "raw_citation",
        "expected_family",
        "expected_title",
        "expected_section",
        "expected_subsection",
        "expected_is_part",
        "expected_canonical",
        "expected_id_member",
    ),
    [
        (
            "42 U.S.C. section 1983",
            "usc",
            42,
            "1983",
            None,
            False,
            "42 U.S.C. § 1983",
            "uscode-42-sec-1983",
        ),
        (
            "42 USC 1983",
            "usc",
            42,
            "1983",
            None,
            False,
            "42 U.S.C. § 1983",
            "42-usc-1983",
        ),
        (
            "42 U.S.C. § 1983",
            "usc",
            42,
            "1983",
            None,
            False,
            "42 U.S.C. § 1983",
            "cornell-usc-42-1983",
        ),
        (
            "18 U.S.C. § 1030(a)(1)",
            "usc",
            18,
            "1030",
            "(a)(1)",
            False,
            "18 U.S.C. § 1030",
            "uscode-18-sec-1030",
        ),
        (
            "17 CFR 240.10b-5",
            "cfr",
            17,
            "240.10b-5",
            None,
            False,
            "17 C.F.R. § 240.10b-5",
            "cfr-title-17-sec-240.10b-5",
        ),
        (
            "17 C.F.R. § 240.10b-5",
            "cfr",
            17,
            "240.10b-5",
            None,
            False,
            "17 C.F.R. § 240.10b-5",
            "17-cfr-240-10b-5",
        ),
        (
            "29 C.F.R. Part 1910",
            "cfr",
            29,
            "1910",
            None,
            True,
            "29 C.F.R. Part 1910",
            "cfr-title-29-part-1910",
        ),
    ],
)
def test_parse_structured_federal_citation_valid_variants(
    raw_citation: str,
    expected_family: str,
    expected_title: int,
    expected_section: str,
    expected_subsection: str | None,
    expected_is_part: bool,
    expected_canonical: str,
    expected_id_member: str,
) -> None:
    parsed = parse_structured_federal_citation(raw_citation)
    assert parsed is not None
    assert parsed.code_family == expected_family
    assert parsed.title == expected_title
    assert parsed.section == expected_section
    assert parsed.subsection == expected_subsection
    assert parsed.is_part is expected_is_part
    assert parsed.canonical_citation == expected_canonical
    assert expected_id_member in parsed.candidate_canonical_ids
    assert expected_canonical in parsed.candidate_citations


def test_extract_citations_handles_sectionless_variants_without_prose_false_positives() -> None:
    text = (
        "42 U.S.C. is a statute, whereas 42 USC 1983, 18 U.S.C. section 1030, "
        "17 CFR 240.10b-5, 29 C.F.R. Part 1910, and 609 U.S. 1106 are citations."
    )
    found = extract_citations(text)
    assert "42 USC 1983" in found
    assert "18 U.S.C. section 1030" in found
    assert "17 CFR 240.10b-5" in found
    assert "29 C.F.R. Part 1910" in found
    assert "609 U.S. 1106" in found
    assert not any("is a statute" in c for c in found)


@pytest.mark.parametrize(
    "citation",
    ["42 U.S.C. § 1983", "42 USC 1983", "18 U.S.C. § 1030", "17 C.F.R. § 240.10b-5"],
)
def test_strict_sql_omits_pg_trgm_for_structured_citations(citation: str) -> None:
    sql_lookup, params_lookup = build_citation_lookup_sql(citation, jurisdiction="US-FED")
    assert "%%" not in sql_lookup
    assert params_lookup["citation"] == citation
    assert "citations_referenced @> ARRAY[%(citation)s]::text[]" in sql_lookup
    assert "structured_canonical_ids" in params_lookup
    assert "structured_citations_lower" in params_lookup

    sql_search_cit, params_search_cit = build_search_query_sql(
        EvidenceQuery(citation=citation, jurisdictions=["US-FED"])
    )
    assert "%%" not in sql_search_cit
    assert params_search_cit["citation"] == citation
    assert "structured_canonical_ids" in params_search_cit

    sql_search_q, params_search_q = build_search_query_sql(
        EvidenceQuery(q=citation, jurisdictions=["US-FED"])
    )
    assert "citation %% %(q)s" not in sql_search_q
    assert "q_structured_canonical_ids" in params_search_q
    assert "q_structured_citations_lower" in params_search_q


def test_unstructured_citation_preserves_pg_trgm_fuzzy_sql() -> None:
    sql_lookup, params_lookup = build_citation_lookup_sql("609 U.S 1106")
    assert "citation %% %(citation)s" in sql_lookup
    assert "docket_number %% %(citation)s" in sql_lookup
    assert params_lookup["citation"] == "609 U.S 1106"


# ---------------------------------------------------------------------------
# R3: Cornell Parsers & ResilientHttpClient.post
# ---------------------------------------------------------------------------


def test_cornell_federal_parsers_valid_and_invalid_pages() -> None:
    usc_html = _cornell_usc_html(
        42,
        "1983",
        "42 U.S. Code § 1983 - Civil action for deprivation of rights",
        "Every person who, under color of any statute, ordinance, regulation, custom, or usage, "
        "subjects any citizen of the United States to the deprivation of any rights shall be liable.",
    )
    usc_rec = parse_cornell_usc_html(
        usc_html,
        title_num=42,
        section="1983",
        page_url="https://www.law.cornell.edu/uscode/text/42/1983",
    )
    assert usc_rec is not None
    assert usc_rec.jurisdiction == "US-FED"
    assert usc_rec.doc_type == DocType.FEDERAL_LAW
    assert usc_rec.doc_subtype == "us_code"
    assert usc_rec.raw_identifier == "uscode-42-sec-1983"
    assert usc_rec.citation == "42 U.S.C. § 1983"
    assert usc_rec.source_name == "cornell_lii"
    assert str(usc_rec.source_url) == "https://www.law.cornell.edu/uscode/text/42/1983"
    assert usc_rec.effective_or_decision_date == date(2024, 1, 1)

    cfr_html = _cornell_cfr_html(
        "29 CFR Part 1910 - Occupational Safety and Health Standards",
        "The standards in this part apply to general industry employment across covered workplaces.",
    )
    cfr_part = parse_cornell_cfr_html(
        cfr_html,
        title_num=29,
        section="1910",
        page_url="https://www.law.cornell.edu/cfr/text/29/part-1910",
        is_part=True,
    )
    assert cfr_part is not None
    assert cfr_part.raw_identifier == "cfr-title-29-part-1910"
    assert cfr_part.citation == "29 C.F.R. Part 1910"

    # Stubs / 404 / empty HTML rejected
    assert (
        parse_cornell_usc_html(
            "<html><body><h1>404 Page Not Found</h1><p>Not found.</p></body></html>",
            title_num=42,
            section="99999",
            page_url="https://www.law.cornell.edu/uscode/text/42/99999",
        )
        is None
    )
    assert (
        parse_cornell_cfr_html(
            "<html><body><div class='section'><p>[Reserved]</p></div></body></html>",
            title_num=17,
            section="999.1",
            page_url="https://www.law.cornell.edu/cfr/text/17/999.1",
        )
        is None
    )


@respx.mock
async def test_resilient_http_client_post_retries_and_uses_header_auth() -> None:
    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers.get("X-Api-Key") == "secret-govinfo-key"
        assert "api_key=" not in str(request.url)
        if attempts == 1:
            return httpx.Response(503, json={"error": "temporary"})
        return httpx.Response(200, json={"results": [{"packageId": "USCOURTS-1"}]})

    respx.post("https://api.govinfo.gov/search").mock(side_effect=_handler)

    async with ResilientHttpClient(timeout_seconds=5.0, max_retries=2) as client:
        data = await client.post_json(
            "https://api.govinfo.gov/search",
            headers={"X-Api-Key": "secret-govinfo-key"},
            json={"query": 'collection:USCOURTS AND "42 U.S.C. § 1983"'},
        )

    assert attempts == 2
    assert data["results"][0]["packageId"] == "USCOURTS-1"


# ---------------------------------------------------------------------------
# R1: Jurisdiction & Sub-Query Enforcement + Fetcher Guard (Unit)
# ---------------------------------------------------------------------------


class _RecordingRetriever:
    def __init__(self, corpus: list[EvidenceItem]) -> None:
        self._corpus = corpus
        self.search_queries: list[EvidenceQuery] = []
        self.lookup_calls: list[tuple[str, str | None]] = []

    async def search(self, query: EvidenceQuery) -> EvidenceSearchResponse:
        self.search_queries.append(query)
        matched: list[EvidenceItem] = []
        for item in self._corpus:
            if query.jurisdictions and item.jurisdiction not in query.jurisdictions:
                continue
            if query.doc_types and item.doc_type not in query.doc_types:
                continue
            matched.append(item)
        return EvidenceSearchResponse(
            items=matched[: query.limit],
            count=len(matched[: query.limit]),
            limit=query.limit,
            offset=query.offset,
            elapsed_ms=1.2,
            query=query,
            effective_search_mode="lexical",
        )

    async def lookup_by_citation(
        self,
        citation: str,
        *,
        jurisdiction: str | None = None,
        limit: int = 10,
        include_full_text: bool = False,
    ) -> list[EvidenceItem]:
        self.lookup_calls.append((citation, jurisdiction))
        out: list[EvidenceItem] = []
        for item in self._corpus:
            if jurisdiction and item.jurisdiction != jurisdiction:
                continue
            if item.citation.lower() == citation.lower():
                out.append(item)
        return out[:limit]


class _SpyFetcher:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def resolve_or_fetch(self, citation: str) -> OnDemandFetchResult:
        self.calls.append(citation)
        return OnDemandFetchResult(citation=citation, fetched_from_source=False)


async def test_r1_federal_only_query_never_dispatches_none_jurisdiction_or_state_law() -> None:
    corpus = [
        _make_evidence_item(
            evidence_id=1,
            jurisdiction="US-FED",
            doc_type=DocType.FEDERAL_LAW,
            citation="42 U.S.C. § 1983",
            title="Civil action for deprivation of rights",
        ),
        _make_evidence_item(
            evidence_id=2,
            jurisdiction="US-CA",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="ca-rights-1",
            citation="Cal. Civ. Code § 52.1",
            title="California Bane Civil Rights Act",
        ),
        _make_evidence_item(
            evidence_id=3,
            jurisdiction="US-NY",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="ny-rights-1",
            citation="N.Y. Civ. Rights Law § 79",
            title="New York Civil Rights Statute",
        ),
        _make_evidence_item(
            evidence_id=4,
            jurisdiction="US-TX",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="tx-rights-1",
            citation="Tex. Civ. Prac. & Rem. Code § 101",
            title="Texas Municipal Tort Claims",
        ),
    ]

    # 1) Deterministic fallback (use_llm=False)
    retriever_det = _RecordingRetriever(corpus)
    agent_det = LegalAnalystAgent(
        retriever_det,  # type: ignore[arg-type]
        settings=Settings(
            llm_api_base_url=None,
            llm_api_key=None,
            llm_model=None,
            embedding_api_base_url=None,
        ),
    )
    brief_det = await agent_det.analyze(
        "Explain 42 U.S.C. § 1983 and municipal rights",
        use_llm=False,
    )
    assert brief_det.evidence_pack.entries
    assert all(e.doc_type != DocType.STATE_LAW for e in brief_det.evidence_pack.entries)
    assert all(e.jurisdiction == "US-FED" for e in brief_det.evidence_pack.entries)
    assert retriever_det.search_queries
    assert all(q.jurisdictions == ["US-FED"] for q in retriever_det.search_queries)

    # 2) Mocked LLM planner returning US-FED + secondary_queries
    retriever_llm = _RecordingRetriever(corpus)
    llm_settings = Settings(
        llm_api_base_url="https://llm.test.local/v1",
        llm_api_key="sk-test",
        llm_model="test-model",
        embedding_api_base_url=None,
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
                            "content": "Under [E1] (42 U.S.C. § 1983, Source: https://www.law.cornell.edu/uscode/text/42/1983), municipal actors are liable."
                        }
                    }
                ]
            },
        )

    with respx.mock:
        respx.post("https://llm.test.local/v1/chat/completions").mock(
            side_effect=_llm_handler
        )
        agent_llm = LegalAnalystAgent(retriever_llm, settings=llm_settings)  # type: ignore[arg-type]
        brief_llm = await agent_llm.analyze(
            "Explain 42 U.S.C. § 1983 and municipal rights",
            use_llm=True,
        )

    assert all(e.doc_type != DocType.STATE_LAW for e in brief_llm.evidence_pack.entries)
    assert retriever_llm.search_queries
    assert any(q.q == "deprivation of rights" for q in retriever_llm.search_queries)
    assert all(q.jurisdictions == ["US-FED"] for q in retriever_llm.search_queries)


async def test_r1_multi_jurisdiction_and_fetcher_guard() -> None:
    corpus = [
        _make_evidence_item(evidence_id=1, jurisdiction="US-FED", doc_type=DocType.FEDERAL_LAW),
        _make_evidence_item(
            evidence_id=2,
            jurisdiction="US-CA",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="ca-1",
            citation="Cal. Civ. Code § 1798.100",
            title="California Privacy",
        ),
        _make_evidence_item(
            evidence_id=3,
            jurisdiction="US-NY",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="ny-1",
            citation="N.Y. Law § 1",
            title="New York Law",
        ),
        _make_evidence_item(
            evidence_id=4,
            jurisdiction="US-TX",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            canonical_id="tx-1",
            citation="Tex. Code § 1",
            title="Texas Law",
        ),
    ]
    retriever = _RecordingRetriever(corpus)
    agent = LegalAnalystAgent(
        retriever,  # type: ignore[arg-type]
        settings=Settings(llm_api_base_url=None, llm_api_key=None, llm_model=None),
    )
    brief = await agent.analyze(
        "Compare federal rights and California privacy statute",
        jurisdictions=["US-FED", "US-CA"],
        use_llm=False,
    )
    assert {e.jurisdiction for e in brief.evidence_pack.entries} <= {"US-FED", "US-CA"}
    assert all(
        q.jurisdictions is not None and set(q.jurisdictions) <= {"US-FED", "US-CA"}
        for q in retriever.search_queries
    )

    # Guard: jurisdictions=["US-CA"] or doc_types=[DocType.CASE] must NOT trigger federal statute fetcher
    spy_fetcher = _SpyFetcher()
    empty_retriever = _RecordingRetriever([])
    guarded_agent = LegalAnalystAgent(
        empty_retriever,  # type: ignore[arg-type]
        settings=Settings(llm_api_base_url=None, llm_api_key=None, llm_model=None),
        on_demand_fetcher=spy_fetcher,  # type: ignore[arg-type]
    )
    await guarded_agent.analyze(
        "How does California apply 42 U.S.C. § 1983?",
        jurisdictions=["US-CA"],
        use_llm=False,
    )
    await guarded_agent.analyze(
        "Show cases discussing 42 U.S.C. § 1983",
        doc_types=[DocType.CASE],
        use_llm=False,
    )
    assert spy_fetcher.calls == []


# ---------------------------------------------------------------------------
# R3: OnDemandLegalFetcher Resilience, Single-Flight, Caching & Packer Unit Tests
# ---------------------------------------------------------------------------


class _InMemoryFetcherStore:
    """Fake async retriever + repository sharing a single-flight pool identity."""

    def __init__(self) -> None:
        self._pool = object()
        self.docs: list[NormalizedLegalDocument] = []

    async def lookup_by_citation(
        self,
        citation: str,
        *,
        jurisdiction: str | None = None,
        limit: int = 10,
        include_full_text: bool = False,
    ) -> list[EvidenceItem]:
        parsed = parse_structured_federal_citation(citation)
        out: list[EvidenceItem] = []
        for idx, doc in enumerate(self.docs, start=1):
            if jurisdiction and doc.jurisdiction != jurisdiction:
                continue
            matched = False
            if parsed is not None:
                cits_lower = {c.lower() for c in parsed.candidate_citations}
                ids_upper = {cid.upper() for cid in parsed.candidate_canonical_ids}
                matched = (
                    doc.citation.lower() in cits_lower
                    or doc.canonical_id.upper() in ids_upper
                    or parsed.canonical_citation in doc.citations_referenced
                )
            elif doc.citation.lower() == citation.lower():
                matched = True
            if matched:
                out.append(
                    EvidenceItem(
                        evidence_id=idx,
                        jurisdiction=doc.jurisdiction,
                        doc_type=doc.doc_type,
                        doc_subtype=doc.doc_subtype,
                        canonical_id=doc.canonical_id,
                        citation=doc.citation,
                        title=doc.title,
                        effective_or_decision_date=doc.effective_or_decision_date,
                        date_precision=doc.date_precision,
                        source_name=doc.source_name,
                        source_url=str(doc.source_url),
                        summary=doc.summary,
                        snippet=doc.summary[:400],
                        full_text=doc.content_text if include_full_text else None,
                        relevance_score=1.0,
                        retrieval_mode="citation",
                        provenance={"citations_referenced": list(doc.citations_referenced)},
                    )
                )
        return out[:limit]

    async def upsert_batch(self, documents: list[NormalizedLegalDocument]) -> Any:
        existing = {(d.jurisdiction, d.doc_type, d.canonical_id): i for i, d in enumerate(self.docs)}
        for doc in documents:
            key = (doc.jurisdiction, doc.doc_type, doc.canonical_id)
            if key in existing:
                self.docs[existing[key]] = doc
            else:
                self.docs.append(doc)
        return {"inserted": len(documents)}


@respx.mock
async def test_on_demand_fetcher_single_flight_and_headers() -> None:
    store = _InMemoryFetcherStore()
    settings = Settings(
        govinfo_api_key="test-govinfo-secret",
        courtlistener_api_token="test-cl-secret",
    )

    cornell_calls = 0

    def _cornell_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal cornell_calls
        cornell_calls += 1
        return httpx.Response(
            200,
            text=_cornell_usc_html(
                42,
                "1983",
                "42 U.S. Code § 1983 - Civil action for deprivation of rights",
                "Every person who under color of any statute deprives rights shall be liable.",
            ),
        )

    def _cl_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Token test-cl-secret"
        assert "token=" not in str(request.url).lower()
        assert "api_key=" not in str(request.url).lower()
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "cluster_id": 12345,
                        "caseName": "Monell v. Department of Social Services",
                        "citation": ["436 U.S. 658"],
                        "dateFiled": "1978-06-06",
                        "absolute_url": "/opinion/12345/monell/",
                        "court": "Supreme Court of the United States",
                        "snippet": "Municipal liability under 42 U.S.C. § 1983.",
                    }
                ]
            },
        )

    def _gi_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Api-Key") == "test-govinfo-secret"
        assert "api_key=" not in str(request.url).lower()
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "packageId": "USCOURTS-ca9-24-100",
                        "granuleId": "USCOURTS-ca9-24-100-0",
                        "title": "Doe v. City",
                        "dateIssued": "2024-05-01",
                        "governmentAuthor": ["United States Court of Appeals"],
                        "teaser": "Section 1983 claim.",
                    }
                ]
            },
        )

    respx.get("https://www.law.cornell.edu/uscode/text/42/1983").mock(side_effect=_cornell_handler)
    respx.get("https://www.courtlistener.com/api/rest/v4/search/").mock(side_effect=_cl_handler)
    respx.post("https://api.govinfo.gov/search").mock(side_effect=_gi_handler)

    # Two independent fetcher instances sharing the same pool identity run concurrently
    f1 = OnDemandLegalFetcher(store, settings=settings, repository=store)  # type: ignore[arg-type]
    f2 = OnDemandLegalFetcher(store, settings=settings, repository=store)  # type: ignore[arg-type]
    res1, res2 = await asyncio.gather(
        f1.resolve_or_fetch("42 U.S.C. § 1983"),
        f2.resolve_or_fetch("42 U.S.C. § 1983"),
    )

    assert cornell_calls == 1
    assert res1.primary_items and res2.primary_items
    assert sum(1 for r in (res1, res2) if r.fetched_from_source) == 1
    assert any(
        "42 U.S.C. § 1983" in d.citations_referenced
        for d in store.docs
        if d.doc_type == DocType.CASE
    )


@respx.mock
async def test_on_demand_fetcher_503_not_negative_cached_and_404_is_negative_cached() -> None:
    store = _InMemoryFetcherStore()
    settings = Settings()

    # 1) Transient 503 on Cornell + 503 on GovInfo sitemap must NOT populate negative_cache
    respx.get("https://www.law.cornell.edu/uscode/text/18/1030").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(
                200,
                text=_cornell_usc_html(
                    18,
                    "1030",
                    "18 U.S. Code § 1030 - Fraud and related activity in connection with computers",
                    "Whoever knowingly accesses a computer without authorization shall be punished.",
                ),
            ),
        ]
    )
    respx.get("https://www.govinfo.gov/sitemap/USCODE_sitemap_index.xml").mock(
        return_value=httpx.Response(503)
    )
    respx.get("https://www.courtlistener.com/api/rest/v4/search/").mock(
        return_value=httpx.Response(200, json={"results": []})
    )

    fetcher = OnDemandLegalFetcher(store, settings=settings, repository=store)  # type: ignore[arg-type]
    first = await fetcher.resolve_or_fetch("18 U.S.C. § 1030")
    assert first.fetched_from_source is False
    assert first.primary_items == []
    assert first.errors

    # Recovers on next attempt because transient errors are never negative-cached
    recovered = await fetcher.resolve_or_fetch("18 U.S.C. § 1030")
    assert recovered.fetched_from_source is True
    assert len(recovered.primary_items) == 1

    # 2) Confirmed 404 across Cornell + GovInfo IS negative-cached
    cornell_404_route = respx.get("https://www.law.cornell.edu/uscode/text/99/9999").mock(
        return_value=httpx.Response(404)
    )
    respx.get("https://www.govinfo.gov/sitemap/USCODE_sitemap_index.xml").mock(
        return_value=httpx.Response(404)
    )

    miss_1 = await fetcher.resolve_or_fetch("99 U.S.C. § 9999")
    assert miss_1.fetched_from_source is False
    assert miss_1.primary_items == []
    calls_after_first_404 = cornell_404_route.call_count

    miss_2 = await fetcher.resolve_or_fetch("99 U.S.C. § 9999")
    assert miss_2.fetched_from_source is False
    assert cornell_404_route.call_count == calls_after_first_404


def test_slice_uscode_html_window_bounds_oversized_govinfo_html() -> None:
    padding = "<p>Preceding statutory content padding. </p>" * 15000  # > 500 KB
    target = "<h3>§ 1983. Civil action for deprivation of rights</h3><p>Every person who...</p>"
    huge_html = f"<html><body>{padding}{target}{padding}</body></html>"
    window = _slice_uscode_html_window(huge_html, section="1983")
    assert window is not None
    assert "Civil action for deprivation of rights" in window
    assert len(window.encode("utf-8")) <= GOVINFO_HTML_WINDOW_BYTES


def test_evidence_packer_prefers_full_text_for_citation_hits() -> None:
    packer = EvidencePacker()
    long_full_text = (
        "Every person who, under color of any statute, ordinance, regulation, custom, or usage, "
        "of any State or Territory or the District of Columbia, subjects, or causes to be subjected, "
        "any citizen of the United States or other person within the jurisdiction thereof to the "
        "deprivation of any rights, privileges, or immunities secured by the Constitution and laws, "
        "shall be liable to the party injured in an action at law, suit in equity, or other proper "
        "proceeding for redress. " * 2
    ).strip()
    short_snippet = long_full_text[:120] + "..."

    item = _make_evidence_item(
        evidence_id=10,
        retrieval_mode="citation",
        snippet=short_snippet,
        full_text=long_full_text,
    )
    pack = packer.pack_items([item], query_text="42 U.S.C. § 1983", excerpt_max_chars=1200)
    assert pack.packed_count == 1
    assert len(pack.entries[0].excerpt) > len(short_snippet)
    assert "suit in equity" in pack.entries[0].excerpt
