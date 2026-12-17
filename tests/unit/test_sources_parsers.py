from __future__ import annotations

import gzip
import io
from datetime import date

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import respx
from pypdf import PdfWriter

from law_usa.agents.rate_limiter import DomainLimitConfig, DomainRateLimiter
from law_usa.agents.state_registry import STATE_REGISTRY
from law_usa.models import DatePrecision, DocType
from law_usa.sources.cornell_state import (
    CornellStateRegulationSource,
    parse_dates_from_notes_text,
)
from law_usa.sources.ecfr import ECFRSource
from law_usa.sources.federal_register import FederalRegisterSource
from law_usa.sources.govinfo import (
    GovInfoStatuteSource,
    GovInfoUSCourtsSource,
    parse_uscourts_mods,
)
from law_usa.sources.http_client import HttpSizeLimitError, ResilientHttpClient
from law_usa.sources.open_us_law import OpenUSLawSource, parse_open_us_law_parquet
from law_usa.sources.scotus import SCOTUSSlipOpinionSource, parse_scotus_date
from law_usa.sources.state_statutes import OnecleStatuteSource, PublicLawStatuteSource


def _fast_limiter() -> DomainRateLimiter:
    fast = DomainLimitConfig(1000.0, 1000.0, 20)
    return DomainRateLimiter(domain_limits={}, fallback_limit=fast)


def _blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@respx.mock
async def test_ecfr_parses_titles_structure_and_div8_sections() -> None:
    respx.get("https://www.ecfr.gov/api/versioner/v1/titles.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "titles": [
                    {
                        "number": 1,
                        "name": "General Provisions",
                        "latest_amended_on": "2025-11-01",
                        "up_to_date_as_of": "2026-12-15",
                        "reserved": False,
                    }
                ]
            },
        )
    )
    respx.get(
        "https://www.ecfr.gov/api/versioner/v1/structure/2026-12-15/title-1.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "type": "title",
                "children": [
                    {
                        "type": "chapter",
                        "reserved": False,
                        "children": [
                            {"type": "part", "identifier": "1", "reserved": False}
                        ],
                    }
                ],
            },
        )
    )
    respx.get(
        "https://www.ecfr.gov/api/versioner/v1/full/2026-12-15/title-1.xml",
        params={"part": "1"},
    ).mock(
        return_value=httpx.Response(
            200,
            text="""<?xml version="1.0" encoding="UTF-8"?>
            <ECFR><DIV5 N="1" TYPE="PART">
              <DIV8 N="1.1" TYPE="SECTION">
                <HEAD>§ 1.1 Definitions.</HEAD>
                <P>As used in this chapter, Federal agency has the meaning given by statute.</P>
              </DIV8>
              <DIV8 N="1.2" TYPE="SECTION">
                <HEAD>§ 1.2 Scope.</HEAD>
                <P>Applies to documents published in the Federal Register.</P>
              </DIV8>
            </DIV5></ECFR>""",
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        records = await ECFRSource(client).fetch(limit=5)

    assert len(records) == 2
    assert records[0].jurisdiction == "US-FED"
    assert records[0].doc_type == DocType.FEDERAL_LAW
    assert records[0].doc_subtype == "cfr"
    assert records[0].citation == "1 C.F.R. § 1.1"
    assert records[0].effective_or_decision_date == date(2025, 11, 1)
    assert "Federal agency" in records[0].content_text


@respx.mock
async def test_federal_register_list_plus_detail_and_fallbacks() -> None:
    respx.get("https://www.federalregister.gov/api/v1/documents.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "document_number": "2026-10001",
                        "title": "Energy Efficiency Rule",
                        "publication_date": "2026-12-10",
                        "html_url": "https://www.federalregister.gov/d/2026-10001",
                    },
                    {
                        "document_number": "2026-10002",
                        "title": "Presidential Proclamation",
                        "publication_date": "2026-12-11",
                        "html_url": "https://www.federalregister.gov/d/2026-10002",
                    },
                ]
            },
        )
    )
    respx.get("https://www.federalregister.gov/api/v1/documents/2026-10001.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "document_number": "2026-10001",
                "citation": "91 FR 70001",
                "title": "Energy Efficiency Rule",
                "publication_date": "2026-12-10",
                "effective_on": "2027-01-15",
                "abstract": "Short abstract.",
                "body_html_url": "https://www.federalregister.gov/documents/full_text/2026-10001.html",
                "agencies": [{"name": "Department of Energy"}],
            },
        )
    )
    respx.get("https://www.federalregister.gov/documents/full_text/2026-10001.html").mock(
        return_value=httpx.Response(
            200,
            text="<html><body><p>Full rule body paragraph from Federal Register.</p></body></html>",
        )
    )
    respx.get("https://www.federalregister.gov/api/v1/documents/2026-10002.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "document_number": "2026-10002",
                "citation": "91 FR 70099",
                "title": "Presidential Proclamation",
                "publication_date": "2026-12-11",
                "effective_on": None,
                "abstract": "Fallback abstract text when body_html_url is absent.",
                "body_html_url": None,
                "agencies": [{"name": "Executive Office of the President"}],
            },
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        records = await FederalRegisterSource(client).fetch(limit=5)

    assert len(records) == 2
    assert records[0].citation == "91 FR 70001"
    assert records[0].effective_or_decision_date == date(2027, 1, 15)
    assert "Full rule body paragraph" in records[0].content_text
    assert records[1].effective_or_decision_date == date(2026, 12, 11)
    assert records[1].content_text == "Fallback abstract text when body_html_url is absent."


@respx.mock
async def test_govinfo_uscode_splits_by_section_and_plaw_rss() -> None:
    respx.get("https://www.govinfo.gov/sitemap/USCODE_sitemap_index.xml").mock(
        return_value=httpx.Response(
            200,
            text="""<?xml version="1.0" encoding="UTF-8"?>
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>https://www.govinfo.gov/sitemap/USCODE_2025_sitemap.xml</loc></sitemap>
            </sitemapindex>""",
        )
    )
    respx.get("https://www.govinfo.gov/sitemap/USCODE_2025_sitemap.xml").mock(
        return_value=httpx.Response(
            200,
            text="""<?xml version="1.0" encoding="UTF-8"?>
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url>
                <loc>https://www.govinfo.gov/app/details/USCODE-2025-title1</loc>
                <lastmod>2026-09-11T03:16:00Z</lastmod>
              </url>
            </urlset>""",
        )
    )
    respx.get(
        "https://www.govinfo.gov/content/pkg/USCODE-2025-title1/html/USCODE-2025-title1.htm"
    ).mock(
        return_value=httpx.Response(
            200,
            text="""<html><body>
            <h1 class="usc-title-head">TITLE 1—GENERAL PROVISIONS</h1>
            <h3 class="section-head">&sect;1. Words denoting number, gender, and so forth</h3>
            <p class="statutory-body">In determining the meaning of any Act of Congress, words importing the singular include the plural.</p>
            <h3 class="section-head">&sect;2. "County" as including "parish"</h3>
            <p class="statutory-body">The word county includes a parish or any other equivalent subdivision.</p>
            </body></html>""",
        )
    )
    respx.get("https://www.govinfo.gov/rss/plaw.xml").mock(
        return_value=httpx.Response(
            200,
            text="""<rss version="2.0"><channel><item>
              <title>Public Law 119 - 80 - Sample Act</title>
              <link>https://www.govinfo.gov/app/details/PLAW-119publ80</link>
              <pubDate>Thu, 11 Jun 2026 15:09:02 +0000</pubDate>
              <description>An act to test public law parsing.</description>
            </item></channel></rss>""",
        )
    )
    respx.get("https://www.govinfo.gov/metadata/pkg/PLAW-119publ80/mods.xml").mock(
        return_value=httpx.Response(
            200,
            text="""<mods xmlns="http://www.loc.gov/mods/v3">
              <titleInfo><title>Sample Public Law 119-80</title></titleInfo>
              <originInfo><dateIssued>2026-06-11</dateIssued></originInfo>
            </mods>""",
        )
    )
    respx.get(
        "https://www.govinfo.gov/content/pkg/PLAW-119publ80/html/PLAW-119publ80.htm"
    ).mock(
        return_value=httpx.Response(
            200,
            text="<html><body><p>Be it enacted by the Senate and House of Representatives...</p></body></html>",
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        src = GovInfoStatuteSource(client)
        uscode = await src.fetch_uscode(limit=5)
        plaws = await src.fetch_public_laws(limit=5)

    assert len(uscode) == 2
    assert uscode[0].citation == "1 U.S.C. § 1"
    assert uscode[1].citation == "1 U.S.C. § 2"
    assert "singular include the plural" in uscode[0].content_text
    assert len(plaws) == 1
    assert plaws[0].citation == "Pub. L. 119-80"
    assert plaws[0].effective_or_decision_date == date(2026, 6, 11)


@respx.mock
async def test_govinfo_uscourts_sorts_lastmod_desc_and_handles_pdf_fallback() -> None:
    respx.get("https://www.govinfo.gov/sitemap/USCOURTS_sitemap_index.xml").mock(
        return_value=httpx.Response(
            200,
            text="""<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap>
                <loc>https://www.govinfo.gov/sitemap/USCOURTS/USCOURTS_cod_2026_sitemap.xml</loc>
                <lastmod>2026-12-10T00:00:00Z</lastmod>
              </sitemap>
            </sitemapindex>""",
        )
    )
    # Intentionally put older item BEFORE newer item to verify lastmod DESC sort
    respx.get(
        "https://www.govinfo.gov/sitemap/USCOURTS/USCOURTS_cod_2026_sitemap.xml"
    ).mock(
        return_value=httpx.Response(
            200,
            text="""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url>
                <loc>https://www.govinfo.gov/app/details/USCOURTS-cod-older</loc>
                <lastmod>2026-01-05T10:00:00Z</lastmod>
              </url>
              <url>
                <loc>https://www.govinfo.gov/app/details/USCOURTS-cod-newest</loc>
                <lastmod>2026-12-12T10:00:00Z</lastmod>
              </url>
            </urlset>""",
        )
    )
    respx.get(
        "https://www.govinfo.gov/metadata/pkg/USCOURTS-cod-newest/mods.xml"
    ).mock(
        return_value=httpx.Response(
            200,
            text="""<mods xmlns="http://www.loc.gov/mods/v3">
              <titleInfo><title>Doe v. Acme Corp.</title></titleInfo>
              <originInfo><dateIssued>2026-12-12</dateIssued></originInfo>
              <extension>
                <caseNumber>1:26-cv-00999</caseNumber>
                <courtName>United States District Court District of Colorado</courtName>
              </extension>
              <relatedItem type="constituent" ID="id-USCOURTS-cod-newest-0">
                <accessId>USCOURTS-cod-newest-0</accessId>
                <dateIssued>2026-12-12</dateIssued>
                <docketText>ORDER granting summary judgment for Defendant.</docketText>
                <location>
                  <url displayLabel="PDF rendition" access="raw object">https://www.govinfo.gov/content/pkg/USCOURTS-cod-newest/pdf/USCOURTS-cod-newest-0.pdf</url>
                  <url displayLabel="Content Detail" access="object in context">https://www.govinfo.gov/app/details/USCOURTS-cod-newest/USCOURTS-cod-newest-0</url>
                </location>
              </relatedItem>
            </mods>""",
        )
    )
    # Blank PDF triggers fallback to docketText
    respx.get(
        "https://www.govinfo.gov/content/pkg/USCOURTS-cod-newest/pdf/USCOURTS-cod-newest-0.pdf"
    ).mock(return_value=httpx.Response(200, content=_blank_pdf_bytes()))

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        records = await GovInfoUSCourtsSource(client).fetch(limit=1)

    assert len(records) == 1
    assert records[0].title == "Doe v. Acme Corp."
    assert records[0].docket_number == "1:26-cv-00999"
    assert records[0].effective_or_decision_date == date(2026, 12, 12)
    assert "ORDER granting summary judgment" in records[0].content_text
    assert records[0].raw_metadata["used_pdf_fallback"] is True


@respx.mock
async def test_scotus_parses_two_digit_dates_and_handles_empty_pdf_fallback() -> None:
    assert parse_scotus_date("9/25/26") == date(2026, 9, 25)
    assert parse_scotus_date("12/01/2025") == date(2025, 12, 1)

    respx.get("https://www.supremecourt.gov/opinions/slipopinion/25").mock(
        return_value=httpx.Response(
            200,
            text="""<html><body><table>
              <tr><th>R-</th><th>Date</th><th>Docket</th><th>Name</th><th>J.</th><th>Citation</th></tr>
              <tr>
                <td>73</td><td>9/25/26</td><td>26A388</td>
                <td><a href="/opinions/25pdf/609us2r73_k5fm.pdf">People Not Politicians v. Onder</a></td>
                <td>PC</td><td>609 U.S. 1106</td>
              </tr>
            </table></body></html>""",
        )
    )
    respx.get("https://www.supremecourt.gov/opinions/25pdf/609us2r73_k5fm.pdf").mock(
        return_value=httpx.Response(200, content=_blank_pdf_bytes())
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        records = await SCOTUSSlipOpinionSource(client).fetch(limit=1)

    assert len(records) == 1
    assert records[0].citation == "609 U.S. 1106"
    assert records[0].docket_number == "26A388"
    assert records[0].effective_or_decision_date == date(2026, 9, 25)
    assert records[0].parties == ["People Not Politicians", "Onder"]
    assert "People Not Politicians v. Onder" in records[0].content_text
    assert records[0].raw_metadata["used_pdf_fallback"] is True


@respx.mock
async def test_cornell_leaf_detection_stub_skipping_notes_date_and_inline_ref_guard() -> None:
    # Verify statutory citation 24-30-202 is rejected in Notes date parsing
    assert parse_dates_from_notes_text("Authority: C.R.S. § 24-30-202") is None
    assert parse_dates_from_notes_text(
        "Filed August 21, 1998; effective October 16, 1998."
    ) == date(1998, 10, 16)

    respx.get("https://www.law.cornell.edu/regulations/colorado").mock(
        return_value=httpx.Response(
            200,
            text="""<html><body>
              <h1>Code of Colorado Regulations</h1>
              <ul class="toc">
                <li><a href="/regulations/colorado/rule-reserved">§ 1 - Reserved</a></li>
                <li><a href="/regulations/colorado/rule-short">§ 2 - Short</a></li>
                <li><a href="/regulations/colorado/rule-substantive">1 CCR 101-1 § 3 - Procurement Rules</a></li>
                <li><a href="/regulations/colorado/rule-nodate">1 CCR 101-1 § 4 - Undated Rule</a></li>
              </ul>
            </body></html>""",
        )
    )
    respx.get("https://www.law.cornell.edu/regulations/colorado/rule-reserved").mock(
        return_value=httpx.Response(
            200,
            text="<html><body><h1>1 CCR 101-1 § 1 - Reserved</h1><div class='statereg-text'><p>[Reserved]</p></div></body></html>",
        )
    )
    respx.get("https://www.law.cornell.edu/regulations/colorado/rule-short").mock(
        return_value=httpx.Response(
            200,
            text="<html><body><h1>1 CCR 101-1 § 2 - Short</h1><div class='statereg-text'><p>Too short.</p></div></body></html>",
        )
    )
    # Leaf page with inline cross-reference link to a bogus/cycle URL inside statereg-text
    respx.get("https://www.law.cornell.edu/regulations/colorado/rule-substantive").mock(
        return_value=httpx.Response(
            200,
            text="""<html><body>
              <h1>1 CCR 101-1 § 3 - Procurement Rules</h1>
              <div class="statereg-text">
                <p>See <a href="/regulations/colorado/inline-cross-ref">24-30-202</a>. Every state agency shall maintain transparent procurement procedures exceeding eighty characters in length for all competitive bids.</p>
              </div>
              <div class="statereg-notes">
                <div class="statereg-note">Authority: C.R.S. 24-30-202. Amended Eff. 03/15/2024.</div>
              </div>
            </body></html>""",
        )
    )
    # Leaf page WITHOUT statereg-text (h1 has §) and NO notes date -> falls back to Last-Modified header
    respx.get("https://www.law.cornell.edu/regulations/colorado/rule-nodate").mock(
        return_value=httpx.Response(
            200,
            headers={"Last-Modified": "Fri, 08 Aug 2025 08:31:07 GMT"},
            text="""<html><body>
              <h1>1 CCR 101-1 § 4 - Undated Rule</h1>
              <div class="tab-pane active">
                <p>This substantive rule applies across Colorado agencies and ensures compliance with state administrative standards without a Notes date block.</p>
              </div>
            </body></html>""",
        )
    )
    # Inline cross-ref route should NEVER be requested
    inline_route = respx.get(
        "https://www.law.cornell.edu/regulations/colorado/inline-cross-ref"
    ).mock(return_value=httpx.Response(404))

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        records = await CornellStateRegulationSource(client).fetch_state(
            STATE_REGISTRY["CO"], limit=5
        )

    assert not inline_route.called
    assert len(records) == 2
    assert records[0].citation == "1 CCR 101-1 § 3"
    assert records[0].effective_or_decision_date == date(2024, 3, 15)
    assert records[0].date_precision == DatePrecision.DAY
    assert records[1].citation == "1 CCR 101-1 § 4"
    assert records[1].effective_or_decision_date == date(2025, 8, 8)
    assert records[1].date_precision == DatePrecision.ESTIMATED


@respx.mock
async def test_public_law_and_onecle_statute_parsers() -> None:
    # Public.Law California
    respx.get("https://california.public.law/codes").mock(
        return_value=httpx.Response(
            200,
            text='<html><body><a href="/codes/civil_code">Civil Code</a></body></html>',
        )
    )
    respx.get("https://california.public.law/codes/civil_code").mock(
        return_value=httpx.Response(
            200,
            text='<html><body><a href="civil_code_section_1">Section 1</a></body></html>',
        )
    )
    respx.get("https://california.public.law/codes/civil_code_section_1").mock(
        return_value=httpx.Response(
            200,
            headers={"Last-Modified": "Fri, 11 Dec 2026 00:27:08 GMT"},
            text="""<html><body>
              <h1>Civil Code section 1</h1>
              <section class="level-0 non-meta">
                This Act shall be known as The Civil Code of the State of California, and is in Four Divisions governing persons, property, and obligations.
              </section>
              <p>Verified: Dec. 10, 2026</p>
            </body></html>""",
        )
    )

    # Onecle Alabama
    respx.get("https://law.onecle.com/alabama/").mock(
        return_value=httpx.Response(
            200,
            text='<html><body><a href="title-1/1-1-1.html">Section 1-1-1</a></body></html>',
        )
    )
    respx.get("https://law.onecle.com/alabama/title-1/1-1-1.html").mock(
        return_value=httpx.Response(
            200,
            headers={"Last-Modified": "Mon, 01 Sep 2025 12:00:00 GMT"},
            text="""<html><body>
              <h1>Code of Alabama - Title 1 - Section 1-1-1 - Meaning of words</h1>
              <p>The following words, whenever they appear in this Code, shall have the signification attached to them in this section unless otherwise apparent.</p>
            </body></html>""",
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        pl_recs = await PublicLawStatuteSource(client).fetch_state(
            STATE_REGISTRY["CA"], limit=2
        )
        oc_recs = await OnecleStatuteSource(client).fetch_state(
            STATE_REGISTRY["AL"], limit=2
        )

    assert len(pl_recs) == 1
    assert pl_recs[0].doc_subtype == "state_statute"
    assert pl_recs[0].jurisdiction == "US-CA"
    assert pl_recs[0].effective_or_decision_date == date(2026, 12, 10)

    assert len(oc_recs) == 1
    assert oc_recs[0].doc_subtype == "state_statute"
    assert oc_recs[0].jurisdiction == "US-AL"
    assert oc_recs[0].citation == "Ala. Code § 1-1-1"
    assert oc_recs[0].effective_or_decision_date == date(2025, 9, 1)


@respx.mock
async def test_http_client_retries_on_429_and_enforces_max_bytes() -> None:
    route = respx.get("https://example.gov/retry").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, text="ok"),
        ]
    )
    respx.get("https://example.gov/huge.pdf").mock(
        return_value=httpx.Response(
            200,
            headers={"Content-Length": "5000"},
            content=b"x" * 5000,
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter(), max_retries=2) as client:
        resp = await client.get("https://example.gov/retry")
        assert resp.text == "ok"
        assert route.call_count == 2

        with pytest.raises(HttpSizeLimitError):
            await client.get_bytes("https://example.gov/huge.pdf", max_bytes=1024)


def _build_parquet_bytes(rows: list[dict[str, object]]) -> bytes:
    table = pa.Table.from_pylist(rows)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


@respx.mock
async def test_open_us_law_parquet_statute_and_constitution_fallback() -> None:
    ca_parquet = _build_parquet_bytes(
        [
            {
                "act_id": "STAT_CA_REPEALED",
                "citation": "Cal. Civ. Code § 1",
                "citation_short": "Cal. Civ. Code § 1",
                "state": "ca",
                "jurisdiction": "US",
                "document_type": "statute",
                "title_name": "Civil Code",
                "section_title": "Section 1",
                "display_path": "Civil Code / § 1",
                "act_status": "repealed",
                "text": "Repealed provision that should be skipped by OpenUSLawSource filtering.",
                "source_url": "https://california.public.law/codes/civil_code_section_1",
                "last_amended_year": 2020,
                "year": 2020,
            },
            {
                "act_id": "STAT_CA_SHORT",
                "citation": "Cal. Civ. Code § 2",
                "citation_short": "Cal. Civ. Code § 2",
                "state": "ca",
                "jurisdiction": "US",
                "document_type": "statute",
                "title_name": "Civil Code",
                "section_title": "Section 2",
                "display_path": "Civil Code / § 2",
                "act_status": "in_force",
                "text": "Too short.",
                "source_url": "https://california.public.law/codes/civil_code_section_2",
                "last_amended_year": 2021,
                "year": 2021,
            },
            {
                "act_id": "STAT_CA_10",
                "citation": "Cal. Civ. Code § 10",
                "citation_short": "Cal. Civ. Code § 10",
                "state": "ca",
                "jurisdiction": "US",
                "document_type": "statute",
                "title_name": "Civil Code",
                "section_title": "Computation of Time",
                "display_path": "Civil Code / § 10",
                "act_status": "in_force",
                "text": "The time in which any act provided by law is to be done is computed by excluding the first day and including the last.",
                "source_url": "https://california.public.law/codes/civil_code_section_10",
                "last_amended_year": 2024,
                "year": 2023,
            },
        ]
    )
    ar_parquet = _build_parquet_bytes(
        [
            {
                "act_id": "SCONST_AR_A2_S1",
                "citation": "Ark. Const. art. 2, § 1",
                "citation_short": "Ark. Const. art. 2, § 1",
                "state": "ar",
                "jurisdiction": "US",
                "document_type": "constitution",
                "title_name": "Arkansas Constitution",
                "section_title": "AR Const., Article 2, Section 1",
                "display_path": "Article 2 / Section 1",
                "act_status": "in_force",
                "text": "All political power is inherent in the people and government is instituted for their protection, security, and benefit.",
                "source_url": "not-a-valid-url",
                "last_amended_year": None,
                "year": None,
            }
        ]
    )

    idx_route = respx.get("https://oss-data-us.vaquill.ai/index.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "files": [
                    {
                        "file": "us_ca_statutes.parquet",
                        "bytes": len(ca_parquet),
                        "url": "https://oss-data-us.vaquill.ai/v2026.09.1/us_ca_statutes.parquet",
                    },
                    {
                        "file": "us_ar_constitutions.parquet",
                        "bytes": len(ar_parquet),
                        "url": "https://oss-data-us.vaquill.ai/v2026.09.1/us_ar_constitutions.parquet",
                    },
                ]
            },
        )
    )
    respx.get("https://oss-data-us.vaquill.ai/v2026.09.1/us_ca_statutes.parquet").mock(
        return_value=httpx.Response(200, content=ca_parquet)
    )
    respx.get(
        "https://oss-data-us.vaquill.ai/v2026.09.1/us_ar_constitutions.parquet"
    ).mock(
        return_value=httpx.Response(
            200,
            headers={"Last-Modified": "Wed, 30 Sep 2026 00:00:00 GMT"},
            content=ar_parquet,
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        src = OpenUSLawSource(client)
        ca_recs = await src.fetch_state(STATE_REGISTRY["CA"], limit=5)
        ar_recs = await src.fetch_state(STATE_REGISTRY["AR"], limit=5)

    # index.json should be cached and fetched only once
    assert idx_route.call_count == 1

    assert len(ca_recs) == 1
    assert ca_recs[0].jurisdiction == "US-CA"
    assert ca_recs[0].doc_subtype == "state_statute"
    assert ca_recs[0].raw_identifier == "STAT_CA_10"
    assert ca_recs[0].citation == "Cal. Civ. Code § 10"
    assert ca_recs[0].effective_or_decision_date == date(2024, 1, 1)
    assert ca_recs[0].date_precision == DatePrecision.YEAR
    assert str(ca_recs[0].source_url) == "https://california.public.law/codes/civil_code_section_10"

    assert len(ar_recs) == 1
    assert ar_recs[0].jurisdiction == "US-AR"
    assert ar_recs[0].doc_subtype == "state_constitution"
    assert ar_recs[0].effective_or_decision_date == date(2026, 9, 30)
    assert ar_recs[0].date_precision == DatePrecision.ESTIMATED
    # Invalid row source_url falls back to parquet URL
    assert (
        str(ar_recs[0].source_url)
        == "https://oss-data-us.vaquill.ai/v2026.09.1/us_ar_constitutions.parquet"
    )


@respx.mock
async def test_http_client_max_bytes_handles_gzip_without_double_decompression() -> None:
    payload = b"Compressed legal document text " * 20
    gz_bytes = gzip.compress(payload)
    respx.get("https://example.gov/compressed.txt").mock(
        return_value=httpx.Response(
            200,
            headers={"Content-Encoding": "gzip", "Content-Length": str(len(gz_bytes))},
            content=gz_bytes,
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter()) as client:
        resp = await client.get("https://example.gov/compressed.txt", max_bytes=1024 * 1024)
        assert resp.content == payload
        assert "content-encoding" not in {k.lower() for k in resp.headers.keys()}


def test_parse_uscourts_mods_identifier_access_id_and_multi_row_group_parquet() -> None:
    mods_xml = """<mods xmlns="http://www.loc.gov/mods/v3">
      <titleInfo><title>Smith v. United States</title></titleInfo>
      <originInfo><dateIssued>2026-11-01</dateIssued></originInfo>
      <relatedItem type="constituent">
        <identifier type="accessId">USCOURTS-ca9-99-0001-0</identifier>
        <docketText>Opinion filed affirming judgment.</docketText>
      </relatedItem>
    </mods>"""
    parsed = parse_uscourts_mods(mods_xml, package_id="USCOURTS-ca9-99-0001")
    assert parsed["constituents"][0]["access_id"] == "USCOURTS-ca9-99-0001-0"

    # Build a multi-row-group Parquet buffer and ensure early-exit works across row groups
    table = pa.Table.from_pylist(
        [
            {
                "act_id": f"WY_RG_{i}",
                "citation": f"Wyo. Stat. § 1-1-{i}",
                "document_type": "statute",
                "title_name": "Title 1",
                "section_title": f"Section {i}",
                "act_status": "in_force",
                "text": f"Wyoming statutory section {i} substantive legal text exceeding minimum length requirement.",
                "source_url": "https://www.wyoleg.gov/statutes",
                "last_amended_year": 2024,
                "year": 2024,
            }
            for i in range(4)
        ]
    )
    buf = io.BytesIO()
    with pq.ParquetWriter(buf, table.schema) as writer:
        writer.write_table(table.slice(0, 2))
        writer.write_table(table.slice(2, 2))
    multi_rg_bytes = buf.getvalue()

    assert pq.ParquetFile(io.BytesIO(multi_rg_bytes)).num_row_groups == 2
    recs = parse_open_us_law_parquet(
        multi_rg_bytes,
        state=STATE_REGISTRY["WY"],
        filename="us_wy_statutes.parquet",
        parquet_url="https://oss-data-us.vaquill.ai/v2026.09.1/us_wy_statutes.parquet",
        limit=3,
    )
    assert [r.raw_identifier for r in recs] == ["WY_RG_0", "WY_RG_1", "WY_RG_2"]
