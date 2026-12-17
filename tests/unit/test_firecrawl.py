from __future__ import annotations

import httpx
import pytest
import respx

# NOTE: law_usa.agents must be imported before law_usa.sources (pre-existing package-level cycle).
from law_usa.agents.normalizer import ValidationNormalizerAgent
from law_usa.models import DocType
from law_usa.sources.firecrawl import (
    DEFAULT_AUTHORITATIVE_LEGAL_DOMAINS,
    FirecrawlConfig,
    FirecrawlConfigUpdate,
    FirecrawlLegalSearchClient,
    FirecrawlSearchHit,
    clean_markdown,
    detect_jurisdiction_from_url,
    hit_to_raw_record,
    is_allowed_legal_url,
    normalize_domain_entry,
    parse_domain_list,
    parse_firecrawl_search_payload,
)

SECRET_KEY = "fc-unit-test-secret-key-0123456789"

_STATUTE_MD = (
    "[Skip to main content](#main)\n"
    "Menu\n"
    "![seal](https://example.gov/seal.png)\n"
    "# 5 U.S. Code § 553 - Rule making\n"
    "(a) This section applies, according to the provisions thereof, except to the extent that "
    "there is involved a military or foreign affairs function of the United States.\n\n"
    "(b) General notice of proposed rule making shall be published in the "
    "[Federal Register](https://www.federalregister.gov), unless persons subject thereto are "
    "named and either personally served or otherwise have actual notice thereof.\n"
    "Privacy Policy\n"
)


def _cloud_cfg(**kw: object) -> FirecrawlConfig:
    base = {"api_key": SECRET_KEY, "source": "database"}
    base.update(kw)
    return FirecrawlConfig(**base)  # type: ignore[arg-type]


def test_parse_v2_web_and_v1_list_payloads() -> None:
    v2 = {
        "success": True,
        "data": {
            "web": [
                {"url": "https://www.law.cornell.edu/uscode/text/5/553", "title": "5 U.S. Code § 553", "markdown": "x"},
                {"url": "https://www.law.cornell.edu/uscode/text/5/553", "title": "dup"},
                {"metadata": {"sourceURL": "https://www.nysenate.gov/legislation/laws/SAP/202", "title": "SAPA 202"}},
                {"title": "no url"},
            ]
        },
    }
    hits = parse_firecrawl_search_payload(v2)
    assert [h.url for h in hits] == [
        "https://www.law.cornell.edu/uscode/text/5/553",
        "https://www.nysenate.gov/legislation/laws/SAP/202",
    ]
    assert hits[1].title == "SAPA 202"

    v1 = {"success": True, "data": [{"url": "https://statutes.capitol.texas.gov/Docs/GV/htm/GV.2001.htm", "description": "Texas APA"}]}
    hits_v1 = parse_firecrawl_search_payload(v1)
    assert len(hits_v1) == 1 and hits_v1[0].description == "Texas APA"
    assert parse_firecrawl_search_payload({"data": None}) == []
    assert parse_firecrawl_search_payload("garbage") == []


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.law.cornell.edu/uscode/text/5/553", True),
        ("https://www.nysenate.gov/legislation/laws/SAP/202", True),
        ("https://statutes.capitol.texas.gov/Docs/GV/htm/GV.2001.htm", True),
        ("https://www.legis.state.ak.us/basis/statutes.asp", True),
        ("https://california.public.law/codes/ca_gov't_code_section_11346", True),
        ("https://law.justia.com/codes/new-york/sap/article-2/202/", True),
        ("https://www.courtlistener.com/opinion/1/x/", True),
        ("https://www.some-lawfirm-blog.com/rulemaking-guide", False),
        ("https://medium.com/@x/apa", False),
        ("https://evilgov.com/phish", False),
        ("https://gov.evil.com/phish", False),
        ("ftp://www.nysenate.gov/x", False),
        ("not a url", False),
        ("", False),
    ],
)
def test_authoritative_domain_filter(url: str, expected: bool) -> None:
    assert is_allowed_legal_url(url) is expected


def test_custom_domain_list_normalization_and_matching() -> None:
    assert normalize_domain_entry("*.gov") == "gov"
    assert normalize_domain_entry(" https://www.Law.Cornell.edu/uscode ") == "law.cornell.edu"
    assert parse_domain_list("*.gov, law.justia.com;;  .us") == ["gov", "law.justia.com", "us"]
    custom = ["law.justia.com"]
    assert is_allowed_legal_url("https://law.justia.com/codes/texas/", custom)
    assert not is_allowed_legal_url("https://www.nysenate.gov/x", custom)
    assert "law.cornell.edu" in DEFAULT_AUTHORITATIVE_LEGAL_DOMAINS
    upd = FirecrawlConfigUpdate(api_base_url="https://api.firecrawl.dev/v2/", allowed_domains="*.gov, law.cornell.edu")
    assert upd.api_base_url == "https://api.firecrawl.dev"
    assert upd.allowed_domains == ["gov", "law.cornell.edu"]
    with pytest.raises(ValueError):
        FirecrawlConfigUpdate(api_base_url="api.firecrawl.dev")


@pytest.mark.parametrize(
    "url,jur",
    [
        ("https://www.law.cornell.edu/uscode/text/5/553", "US-FED"),
        ("https://www.ecfr.gov/current/title-1/part-1", "US-FED"),
        ("https://www.nysenate.gov/legislation/laws/SAP/202", "US-NY"),
        ("https://statutes.capitol.texas.gov/Docs/GV/htm/GV.2001.htm", "US-TX"),
        ("https://law.justia.com/codes/new-york/sap/article-2/202/", "US-NY"),
        ("https://law.justia.com/codes/north-carolina/chapter-150b/", "US-NC"),
        ("https://california.public.law/codes/ca_gov't_code_section_11346", "US-CA"),
        ("https://www.law.cornell.edu/regulations/texas/1-Tex-Admin-Code-SS-91-1", "US-TX"),
        ("https://legislature.mi.gov/Laws/MCLSearch", "US-MI"),
        ("https://www.legis.state.ak.us/basis/statutes.asp", "US-AK"),
        ("https://www.some.gov/page", None),
        ("https://codes.ohio.gov/ohio-revised-code/section-119.03", "US-OH"),
        ("https://www.legis.iowa.gov/law", "US-IA"),
        ("https://www.in.gov/iga/", "US-IN"),
        ("https://dos.ny.gov/state-administrative-procedure-act", "US-NY"),
        ("https://www.mass.gov/codes", "US-MA"),
        ("https://www.benefits.va.gov/benefits", "US-FED"),
        ("https://www.indianaffairs.gov/regulations", "US-FED"),
        ("https://law.lis.virginia.gov/vacode/2.2-4007/", "US-VA"),
    ],
)
def test_jurisdiction_detection_from_url(url: str, jur: str | None) -> None:
    assert detect_jurisdiction_from_url(url) == jur


def test_clean_markdown_strips_navigation_images_and_links() -> None:
    cleaned = clean_markdown(_STATUTE_MD)
    assert "Skip to" not in cleaned
    assert "Menu" not in cleaned.split("\n")
    assert "seal.png" not in cleaned
    assert "https://www.federalregister.gov" not in cleaned
    assert "published in the Federal Register" in cleaned
    assert "Privacy Policy" not in cleaned
    assert clean_markdown("") == ""


def test_hit_to_raw_record_cornell_usc_and_state_page() -> None:
    hit = FirecrawlSearchHit(
        url="https://www.law.cornell.edu/uscode/text/5/553",
        title="5 U.S. Code § 553 - Rule making",
        markdown=_STATUTE_MD,
    )
    raw = hit_to_raw_record(hit, query="rulemaking notice", jurisdiction_hint="US-NY")
    assert raw is not None
    assert raw.jurisdiction == "US-FED"  # URL beats the hint
    assert raw.citation == "5 U.S.C. § 553"
    assert raw.raw_identifier == "cornell-usc-5-553"
    assert raw.doc_type == DocType.FEDERAL_LAW and raw.doc_subtype == "us_code"
    assert raw.source_name == "firecrawl_search"
    doc = ValidationNormalizerAgent().normalize_record(raw)
    assert doc.content_hash and str(doc.source_url).startswith("https://www.law.cornell.edu/")

    ny = FirecrawlSearchHit(
        url="https://www.nysenate.gov/legislation/laws/SAP/202",
        title="New York State Administrative Procedure Act Section 202 Rule making procedures",
        markdown="Section 202. Rule making procedures. " * 10,
    )
    ny_raw = hit_to_raw_record(ny, query="rulemaking", jurisdiction_hint=None)
    assert ny_raw is not None
    assert ny_raw.jurisdiction == "US-NY"
    assert ny_raw.doc_type == DocType.STATE_LAW and ny_raw.doc_subtype == "state_statute"
    assert ny_raw.raw_identifier.startswith("firecrawl-")

    thin = FirecrawlSearchHit(url="https://www.nysenate.gov/x", title="x", markdown="short", description="tiny")
    assert hit_to_raw_record(thin, query="q", jurisdiction_hint="US-NY") is None

    unknown_host = FirecrawlSearchHit(url="https://www.some.gov/rules", title="Agency rules", markdown="Rule text " * 30)
    # The page never names Texas: it must not be stored as Texas law just because of the hint.
    assert hit_to_raw_record(unknown_host, query="q", jurisdiction_hint="US-TX") is None
    tx_named = unknown_host.model_copy(update={"title": "Texas agency rules"})
    hinted = hit_to_raw_record(tx_named, query="q", jurisdiction_hint="US-TX")
    assert hinted is not None and hinted.jurisdiction == "US-TX"
    # A US-FED hint is accepted for .gov hosts; a non-.gov page without U.S.C./C.F.R. is skipped.
    fed = hit_to_raw_record(unknown_host, query="q", jurisdiction_hint="US-FED")
    assert fed is not None and fed.jurisdiction == "US-FED"
    casetext = FirecrawlSearchHit(url="https://casetext.com/statute/x", title="Rules", markdown="Rule text " * 30)
    assert hit_to_raw_record(casetext, query="q", jurisdiction_hint="US-FED") is None
    assert hit_to_raw_record(casetext, query="q", jurisdiction_hint=None) is None


def test_config_semantics_and_key_masking() -> None:
    assert not FirecrawlConfig(api_key="").is_configured  # Cloud needs a key
    assert FirecrawlConfig(api_base_url="http://firecrawl.internal:3002").is_configured  # self-hosted keyless
    cfg = _cloud_cfg()
    assert cfg.is_active
    assert not cfg.model_copy(update={"enabled": False}).is_active
    public = cfg.to_public()
    dumped = public.model_dump_json()
    assert SECRET_KEY not in dumped
    assert public.has_api_key and public.api_key_masked.startswith("fc-u")
    assert public.effective_allowed_domains == list(DEFAULT_AUTHORITATIVE_LEGAL_DOMAINS)


async def test_client_v2_search_filters_domains_and_sends_auth() -> None:
    cfg = _cloud_cfg(max_results=3)
    seen: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = request.content
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "web": [
                        {"url": "https://www.law.cornell.edu/uscode/text/5/553", "title": "5 U.S. Code § 553", "markdown": _STATUTE_MD},
                        {"url": "https://www.random-blog.com/apa", "title": "blog", "markdown": "x" * 500},
                    ]
                },
            },
        )

    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.firecrawl.dev/v2/search").mock(side_effect=_handler)
        res = await FirecrawlLegalSearchClient(cfg).asearch("5 USC 553 rulemaking")
    assert res.error is None
    assert seen["auth"] == f"Bearer {SECRET_KEY}"
    assert b'"limit":3' in seen["body"] or b'"limit": 3' in seen["body"]  # type: ignore[operator]
    assert [h.url for h in res.hits] == ["https://www.law.cornell.edu/uscode/text/5/553"]
    assert res.rejected_urls == ["https://www.random-blog.com/apa"]
    assert res.endpoint.endswith("/v2/search")


async def test_client_falls_back_to_v1_on_404_for_self_hosted() -> None:
    cfg = FirecrawlConfig(api_base_url="http://firecrawl.local:3002", source="database")
    with respx.mock(assert_all_called=True) as router:
        router.post("http://firecrawl.local:3002/v2/search").mock(return_value=httpx.Response(404, text="Not Found"))
        router.post("http://firecrawl.local:3002/v1/search").mock(
            return_value=httpx.Response(
                200,
                json={"success": True, "data": [{"url": "https://www.nysenate.gov/legislation/laws/SAP/202", "markdown": "y" * 300}]},
            )
        )
        res = await FirecrawlLegalSearchClient(cfg).asearch("NY SAPA 202")
    assert res.error is None
    assert res.endpoint.endswith("/v1/search")
    assert len(res.hits) == 1


@pytest.mark.parametrize("status,needle", [(401, "invalid or missing API key"), (402, "credits"), (429, "rate limited"), (500, "HTTP 500")])
async def test_client_http_errors_are_reported_not_raised(status: int, needle: str) -> None:
    with respx.mock() as router:
        router.post("https://api.firecrawl.dev/v2/search").mock(
            return_value=httpx.Response(status, json={"error": "nope"})
        )
        res = await FirecrawlLegalSearchClient(_cloud_cfg()).asearch("q")
    assert res.hits == []
    assert res.error is not None and needle in res.error
    assert SECRET_KEY not in res.error


async def test_client_timeout_and_unconfigured_are_safe() -> None:
    with respx.mock() as router:
        router.post("https://api.firecrawl.dev/v2/search").mock(side_effect=httpx.ReadTimeout("slow"))
        res = await FirecrawlLegalSearchClient(_cloud_cfg()).asearch("q")
    assert res.error is not None and "ReadTimeout" in res.error

    res2 = await FirecrawlLegalSearchClient(FirecrawlConfig(api_key="")).asearch("q")
    assert res2.error is not None and "not configured" in res2.error
    res3 = await FirecrawlLegalSearchClient(_cloud_cfg()).asearch("   ")
    assert res3.error == "Empty Firecrawl query"
