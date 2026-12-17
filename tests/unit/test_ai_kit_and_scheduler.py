from __future__ import annotations

import io
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import respx

from law_usa.agents.rate_limiter import DomainLimitConfig, DomainRateLimiter
from law_usa.agents.state_registry import STATE_REGISTRY
from law_usa.ai.packer import EvidencePacker
from law_usa.ai.tools import get_gemini_tools, get_openai_tools
from law_usa.models import DatePrecision, DocType
from law_usa.retrieval.retriever import EvidenceItem
from law_usa.scheduler import compute_next_run_time
from law_usa.sources.federal_register import FederalRegisterSource
from law_usa.sources.http_client import ResilientHttpClient
from law_usa.sources.open_us_law import OpenUSLawSource
from law_usa.sources.scotus import SCOTUSSlipOpinionSource


def _fast_limiter() -> DomainRateLimiter:
    fast = DomainLimitConfig(1000.0, 1000.0, 50)
    return DomainRateLimiter(domain_limits={}, fallback_limit=fast)


def _ev_item(
    *,
    eid: int,
    jurisdiction: str,
    doc_type: DocType,
    doc_subtype: str,
    citation: str,
    canonical_id: str,
    score: float,
    snippet: str = "Substantive legal authority excerpt discussing statutory compliance.",
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=eid,
        jurisdiction=jurisdiction,
        doc_type=doc_type,
        doc_subtype=doc_subtype,
        canonical_id=canonical_id,
        citation=citation,
        title=f"Title for {citation}",
        effective_or_decision_date=date(2025, 3, 1),
        date_precision=DatePrecision.DAY,
        source_name="test_source",
        source_url="https://example.gov/law",
        snippet=snippet,
        relevance_score=score,
        retrieval_mode="hybrid",
    )


def test_evidence_packer_authority_order_dedupe_and_budget() -> None:
    items = [
        _ev_item(
            eid=1,
            jurisdiction="US-CA",
            doc_type=DocType.STATE_LAW,
            doc_subtype="state_statute",
            citation="Cal. Civ. Code § 1798.100",
            canonical_id="ca-1798-100",
            score=0.95,
        ),
        _ev_item(
            eid=2,
            jurisdiction="US-FED",
            doc_type=DocType.CASE,
            doc_subtype="scotus_opinion",
            citation="609 U.S. 1106",
            canonical_id="scotus-609-1106",
            score=0.80,
        ),
        # Duplicate canonical_id should be deduplicated
        _ev_item(
            eid=3,
            jurisdiction="US-FED",
            doc_type=DocType.CASE,
            doc_subtype="scotus_opinion",
            citation="609 U.S. 1106",
            canonical_id="scotus-609-1106",
            score=0.75,
        ),
        _ev_item(
            eid=4,
            jurisdiction="US-FED",
            doc_type=DocType.FEDERAL_LAW,
            doc_subtype="us_code",
            citation="42 U.S.C. § 1983",
            canonical_id="uscode-42-1983",
            score=0.88,
        ),
    ]

    pack = EvidencePacker().pack_items(
        items,
        query_text="constitutional civil rights",
        effective_search_mode="hybrid",
        max_tokens=3000,
    )
    assert pack.total_candidates == 3
    assert pack.packed_count == 3
    # SCOTUS (#1) -> U.S. Code (#2) -> State Statute (#7)
    assert [e.handle for e in pack.entries] == ["[E1]", "[E2]", "[E3]"]
    assert pack.entries[0].doc_subtype == "scotus_opinion"
    assert pack.entries[1].doc_subtype == "us_code"
    assert pack.entries[2].doc_subtype == "state_statute"
    assert "[E1] 609 U.S. 1106" in pack.formatted_context


def test_openai_and_gemini_tool_schemas() -> None:
    oai = get_openai_tools()
    gem = get_gemini_tools()
    assert len(oai) == 5
    assert len(gem) == 5
    names_oai = {t["function"]["name"] for t in oai}
    names_gem = {t["name"] for t in gem}
    assert names_oai == names_gem == {
        "search_us_law",
        "lookup_legal_citation",
        "get_legal_document",
        "pack_legal_evidence",
        "get_law_coverage_stats",
    }


def test_compute_next_run_time_cron_and_interval() -> None:
    tz = ZoneInfo("Asia/Ho_Chi_Minh")
    base = datetime(2026, 12, 17, 1, 30, 0, tzinfo=tz)
    nxt = compute_next_run_time(
        cron_expression="0 2 * * *", tz_name="Asia/Ho_Chi_Minh", now=base
    )
    assert nxt.hour == 2 and nxt.minute == 0 and nxt.day == 17

    nxt_int = compute_next_run_time(
        interval_hours=6.0, tz_name="Asia/Ho_Chi_Minh", now=base
    )
    assert nxt_int.hour == 7 and nxt_int.minute == 30

    with pytest.raises(ValueError):
        compute_next_run_time(cron_expression="not a cron")


@respx.mock
async def test_federal_register_multipage_pagination() -> None:
    def _list_handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("page", "1"))
        if page == 1:
            return httpx.Response(
                200,
                json={
                    "total_pages": 2,
                    "next_page_url": "https://www.federalregister.gov/api/v1/documents.json?page=2",
                    "results": [
                        {
                            "document_number": "2026-00001",
                            "title": "Rule One",
                            "publication_date": "2026-05-01",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "total_pages": 2,
                "next_page_url": None,
                "results": [
                    {
                        "document_number": "2026-00002",
                        "title": "Rule Two",
                        "publication_date": "2026-04-15",
                    }
                ],
            },
        )

    respx.get("https://www.federalregister.gov/api/v1/documents.json").mock(
        side_effect=_list_handler
    )
    for num in ("2026-00001", "2026-00002"):
        respx.get(
            f"https://www.federalregister.gov/api/v1/documents/{num}.json"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "document_number": num,
                    "citation": f"91 FR {num}",
                    "title": f"Rule {num}",
                    "publication_date": "2026-05-01",
                    "abstract": f"Substantive federal register notice text for {num}.",
                },
            )
        )

    async with ResilientHttpClient(rate_limiter=_fast_limiter(), max_retries=0) as http:
        src = FederalRegisterSource(http)
        recs = await src.fetch(limit=2)
    assert [r.raw_identifier for r in recs] == ["fr-2026-00001", "fr-2026-00002"]


@respx.mock
async def test_scotus_multi_term_historical_sweep() -> None:
    respx.get("https://www.supremecourt.gov/opinions/slipopinion/25").mock(
        return_value=httpx.Response(
            200,
            text="<table><tr><td>1</td><td>2/10/26</td><td>25-1</td><td>Case A v. US</td><td>RO</td><td>609 U.S. 1</td></tr></table>",
        )
    )
    respx.get("https://www.supremecourt.gov/opinions/slipopinion/24").mock(
        return_value=httpx.Response(
            200,
            text="<table><tr><td>1</td><td>5/10/25</td><td>24-1</td><td>Case B v. US</td><td>TH</td><td>605 U.S. 1</td></tr></table>",
        )
    )
    respx.get("https://www.supremecourt.gov/opinions/slipopinion/23").mock(
        return_value=httpx.Response(
            200,
            text="<table><tr><td>1</td><td>6/10/24</td><td>23-1</td><td>Case C v. US</td><td>SO</td><td>602 U.S. 1</td></tr></table>",
        )
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter(), max_retries=0) as http:
        src = SCOTUSSlipOpinionSource(http)
        recs = await src.fetch(limit=3)
    assert len(recs) == 3
    assert [r.raw_metadata["term"] for r in recs] == ["25", "24", "23"]


@respx.mock
async def test_open_us_law_disk_cache_offset_and_multifile(tmp_path: Path) -> None:
    def _make_parquet(rows: list[dict[str, object]]) -> bytes:
        table = pa.Table.from_pylist(rows)
        buf = io.BytesIO()
        pq.write_table(table, buf)
        return buf.getvalue()

    stat_bytes = _make_parquet(
        [
            {
                "act_id": f"ca-stat-{i}",
                "citation": f"Cal. Code § {i}",
                "section_title": f"Section {i}",
                "text": f"California statutory text for section {i} establishing binding duties and remedies.",
                "year": 2024,
                "source_url": f"https://example.gov/ca/{i}",
            }
            for i in range(1, 6)
        ]
    )
    const_bytes = _make_parquet(
        [
            {
                "act_id": "ca-const-1",
                "citation": "Cal. Const. art. I, § 1",
                "section_title": "Inalienable Rights",
                "text": "All people are by nature free and independent and have inalienable rights including privacy.",
                "year": 2024,
                "source_url": "https://example.gov/ca/const/1",
            }
        ]
    )

    respx.get("https://oss-data-us.vaquill.ai/index.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "files": [
                    {
                        "file": "us_ca_statutes.parquet",
                        "url": "https://oss-data-us.vaquill.ai/us_ca_statutes.parquet",
                        "bytes": len(stat_bytes),
                    },
                    {
                        "file": "us_ca_constitutions.parquet",
                        "url": "https://oss-data-us.vaquill.ai/us_ca_constitutions.parquet",
                        "bytes": len(const_bytes),
                    },
                ]
            },
        )
    )
    stat_route = respx.get("https://oss-data-us.vaquill.ai/us_ca_statutes.parquet").mock(
        return_value=httpx.Response(200, content=stat_bytes)
    )
    const_route = respx.get("https://oss-data-us.vaquill.ai/us_ca_constitutions.parquet").mock(
        return_value=httpx.Response(200, content=const_bytes)
    )

    async with ResilientHttpClient(rate_limiter=_fast_limiter(), max_retries=0) as http:
        src = OpenUSLawSource(http, cache_dir=tmp_path)
        recs1 = await src.fetch_state(
            STATE_REGISTRY["CA"],
            limit=25,
            include_all_files=True,
            start_row_offset=2,
        )
        # 3 statutes after offset=2 (3,4,5) + 1 constitution
        assert len(recs1) == 4
        assert any(r.doc_subtype == "state_constitution" for r in recs1)
        assert stat_route.call_count == 1
        assert const_route.call_count == 1

        # Second call uses disk cache -> zero additional HTTP downloads
        recs2 = await src.fetch_state(
            STATE_REGISTRY["CA"],
            limit=25,
            include_all_files=True,
            start_row_offset=0,
        )
        assert len(recs2) == 6
        assert stat_route.call_count == 1
        assert const_route.call_count == 1
