from __future__ import annotations

import io
import logging
from datetime import date
from typing import Any

import httpx
import pytest
import respx

import law_usa.agents  # noqa: F401
from law_usa.agents.on_demand_fetcher import (
    OnDemandLegalFetcher,
    _slice_uscode_html_window,
)
from law_usa.config import Settings
from law_usa.models import DatePrecision, DocType, NormalizedLegalDocument, parse_structured_federal_citation
from law_usa.retrieval.retriever import EvidenceItem, build_citation_lookup_sql
from law_usa.sources.ecfr import parse_ecfr_xml
from law_usa.sources.govinfo import split_uscode_html
from law_usa.sources.http_client import ResilientHttpClient

# Real XML shape returned by https://www.ecfr.gov/api/versioner/v1/full/{date}/title-17.xml?part=240&section=240.10b-5
# Note: eCFR returns <DIV8> as the root element (NOT wrapped in <DLPSTEXTCLASS><TEXT><BODY><DIV5>).
_REAL_ECFR_SINGLE_SECTION_XML = """<?xml version="1.0" encoding="UTF-8"?>
<DIV8 N="240.10b-5" TYPE="SECTION" hierarchy_metadata="{&quot;path&quot;:&quot;/on/_SUBSTITUTE_DATE_/title-17/section-240.10b-5&quot;,&quot;citation&quot;:&quot;17 CFR 240.10b-5&quot;}">
<HEAD>§ 240.10b-5 Employment of manipulative and deceptive devices.</HEAD>
<P>It shall be unlawful for any person, directly or indirectly, by the use of any means or instrumentality of interstate commerce, or of the mails or of any facility of any national securities exchange,</P>
<P>(a) To employ any device, scheme, or artifice to defraud,</P>
<P>(b) To make any untrue statement of a material fact or to omit to state a material fact necessary in order to make the statements made, in the light of the circumstances under which they were made, not misleading, or</P>
<P>(c) To engage in any act, practice, or course of business which operates or would operate as a fraud or deceit upon any person,</P>
<FP>in connection with the purchase or sale of any security.</FP>
<SECAUTH TYPE="N">(Sec. 10; 48 Stat. 891; 15 U.S.C. 78j)</SECAUTH>
<CITA TYPE="N">[13 FR 8183, Dec. 22, 1948, as amended at 16 FR 7928, Aug. 11, 1951]</CITA>
</DIV8>"""


def test_parse_ecfr_xml_parses_real_root_div8_single_section_response() -> None:
    """Regression for R3: eCFR ?part=240&section=240.10b-5 returns <DIV8> as XML root."""
    records = parse_ecfr_xml(
        _REAL_ECFR_SINGLE_SECTION_XML.encode("utf-8"),
        title_number=17,
        title_name="Commodity and Securities Exchanges",
        part_number="240",
        effective_date=date(2026, 1, 15),
        date_precision=DatePrecision.DAY,
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.citation == "17 C.F.R. § 240.10b-5"
    assert rec.raw_identifier == "cfr-title-17-sec-240.10b-5"
    assert rec.raw_metadata["section_number"] == "240.10b-5"
    assert "manipulative and deceptive devices" in rec.title
    assert "purchase or sale of any security" in rec.content_text


class _MinimalAsyncStore:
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
                )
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
        self.docs.extend(documents)
        return {"inserted": len(documents)}


@respx.mock
async def test_on_demand_fetcher_uses_ecfr_primary_without_cornell_fallback_on_root_div8() -> None:
    """Regression for R3: 17 C.F.R. § 240.10b-5 must succeed directly from eCFR root-<DIV8> XML."""
    store = _MinimalAsyncStore()
    settings = Settings(govinfo_api_key=None, courtlistener_api_token=None)

    respx.get("https://www.ecfr.gov/api/versioner/v1/titles.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "titles": [
                    {
                        "number": 17,
                        "name": "Commodity and Securities Exchanges",
                        "latest_amended_on": "2026-01-10",
                        "latest_issue_date": "2026-01-15",
                        "up_to_date_as_of": "2026-01-15",
                        "reserved": False,
                    }
                ]
            },
        )
    )
    respx.get(
        "https://www.ecfr.gov/api/versioner/v1/full/2026-01-15/title-17.xml",
        params={"part": "240", "section": "240.10b-5"},
    ).mock(return_value=httpx.Response(200, text=_REAL_ECFR_SINGLE_SECTION_XML))

    # Simulate Cornell LII unavailable so official eCFR primary must succeed on its own.
    respx.get("https://www.law.cornell.edu/cfr/text/17/240.10b-5").mock(
        return_value=httpx.Response(503)
    )
    respx.get("https://www.courtlistener.com/api/rest/v4/search/").mock(
        return_value=httpx.Response(401)
    )

    fetcher = OnDemandLegalFetcher(store, settings=settings, repository=store)  # type: ignore[arg-type]
    result = await fetcher.resolve_or_fetch("17 C.F.R. § 240.10b-5")

    assert result.fetched_from_source is True
    assert result.primary_items
    assert result.primary_items[0].source_name == "ecfr"
    assert (
        result.primary_items[0].source_url
        == "https://www.ecfr.gov/current/title-17/part-240/section-240.10b-5"
    )


@respx.mock
async def test_http_client_redacts_secrets_in_retry_logs() -> None:
    """Security regression: query-string secrets never appear in ResilientHttpClient logs."""
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    http_logger = logging.getLogger("law_usa.sources.http_client")
    http_logger.addHandler(handler)
    try:
        respx.get("https://api.example.local/search").mock(
            side_effect=[httpx.Response(503), httpx.Response(200, json={"ok": True})]
        )
        async with ResilientHttpClient(timeout_seconds=5.0, max_retries=1) as client:
            resp = await client.get(
                "https://api.example.local/search?api_key=SECRET_KEY_VALUE&token=SECRET_TOK_VALUE",
                headers={"X-Api-Key": "HEADER_SECRET_VALUE"},
            )
            assert resp.status_code == 200
    finally:
        http_logger.removeHandler(handler)

    logged = log_stream.getvalue()
    assert "SECRET_KEY_VALUE" not in logged
    assert "SECRET_TOK_VALUE" not in logged
    assert "HEADER_SECRET_VALUE" not in logged


@pytest.mark.parametrize(
    "heading_html",
    [
        '<h3 class="section-head">&sect;1983. Civil action for deprivation of rights</h3><p class="statutory-body">Every person who deprives rights shall be liable.</p>',
        '<h3 class="section-head">&#167; 1983. Civil action for deprivation of rights</h3><p class="statutory-body">Every person who deprives rights shall be liable.</p>',
        '<h4 class="section-head">§1983. Civil action</h4><p>Every person who deprives rights shall be liable.</p>',
    ],
)
def test_govinfo_window_slice_and_split_handles_heading_variants(heading_html: str) -> None:
    big_html = "<html><body>" + ("<p>filler</p>" * 1000) + heading_html + "</body></html>"
    window = _slice_uscode_html_window(big_html, section="1983")
    assert window is not None
    records = split_uscode_html(
        window,
        pkg_id="USCODE-2024-title42",
        title_num=42,
        effective_date=date(2024, 1, 1),
        date_precision=DatePrecision.YEAR,
        max_sections=2,
    )
    assert records
    assert records[0].raw_identifier == "uscode-42-sec-1983"


def test_build_citation_lookup_sql_subsection_includes_base_section_and_no_trigram() -> None:
    sql, params = build_citation_lookup_sql("42 U.S.C. § 1983(a)", jurisdiction="US-FED")
    assert "%%" not in sql
    assert "42 u.s.c. § 1983" in params["structured_citations_lower"]
    assert "42 u.s.c. § 1983(a)" in params["structured_citations_lower"]
