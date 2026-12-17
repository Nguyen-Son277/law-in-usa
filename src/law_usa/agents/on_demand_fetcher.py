from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import weakref
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from law_usa.agents.normalizer import ValidationNormalizerAgent, parse_http_or_iso_date
from law_usa.config import Settings, get_settings
from law_usa.db.repository import AsyncLegalDocumentRepository
from law_usa.models import (
    DatePrecision,
    DocType,
    RawLegalRecord,
    StructuredFederalCitation,
    normalize_inline_text,
    parse_structured_federal_citation,
)
from law_usa.retrieval.retriever import AsyncLegalEvidenceRetriever, EvidenceItem
from law_usa.sources.cornell_federal import parse_cornell_cfr_html, parse_cornell_usc_html
from law_usa.sources.ecfr import ECFR_BASE_URL, _parse_iso_date, parse_ecfr_xml
from law_usa.sources.govinfo import (
    GOVINFO_BASE,
    _USCODE_TITLE_RE,
    _parse_date_flexible,
    parse_sitemap_index,
    parse_urlset_sorted_desc,
    split_uscode_html,
)
from law_usa.sources.http_client import HttpClientError, ResilientHttpClient

logger = logging.getLogger(__name__)

NEGATIVE_CACHE_TTL_SECONDS = 300.0
ECFR_TITLES_CACHE_TTL_SECONDS = 600.0
PRIMARY_FETCH_TIMEOUT_SECONDS = 10.0
RELATED_CASES_TIMEOUT_SECONDS = 8.0
GOVINFO_HTML_WINDOW_BYTES = 256 * 1024
MAX_CFR_PART_SECTIONS = 10

COURTLISTENER_SEARCH_URL = "https://www.courtlistener.com/api/rest/v4/search/"
GOVINFO_SEARCH_URL = "https://api.govinfo.gov/search"


class OnDemandFetchResult(BaseModel):
    """Result returned by OnDemandLegalFetcher.resolve_or_fetch."""

    citation: str
    fetched_from_source: bool = False
    primary_items: list[EvidenceItem] = Field(default_factory=list)
    related_cases: list[EvidenceItem] = Field(default_factory=list)
    official_urls: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


@dataclass
class _LoopFetcherState:
    """Event-loop-scoped single-flight locks and short-TTL caches."""

    locks: dict[tuple[int, str], asyncio.Lock] = field(default_factory=dict)
    negative_cache: dict[tuple[int, str], float] = field(default_factory=dict)
    ecfr_titles_cache: tuple[float, list[dict[str, Any]]] | None = None


_LOOP_STATES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopFetcherState] = (
    weakref.WeakKeyDictionary()
)


def _get_loop_state() -> _LoopFetcherState:
    loop = asyncio.get_running_loop()
    state = _LOOP_STATES.get(loop)
    if state is None:
        state = _LoopFetcherState()
        _LOOP_STATES[loop] = state
    return state


def _dedupe_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        cleaned = u.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _strip_html_tags(value: str) -> str:
    if not value:
        return ""
    if "<" not in value:
        return normalize_inline_text(value)
    return normalize_inline_text(BeautifulSoup(value, "lxml").get_text(" ", strip=True))


def _split_case_parties(case_name: str) -> list[str]:
    for sep in (" v. ", " vs. ", " v "):
        if sep in case_name:
            left, right = case_name.split(sep, 1)
            return [p.strip() for p in (left, right) if p.strip()]
    return []


def _slice_uscode_html_window(html: str, *, section: str) -> str | None:
    """Pre-slice a bounded <= 256 KB window around the matching U.S.C. section heading."""
    if not html:
        return None
    pattern = re.compile(
        rf"<h[34][^>]*>\s*(?:&sect;|&#167;|§)\s*{re.escape(section)}\b",
        re.IGNORECASE,
    )
    match = pattern.search(html)
    if match is None:
        return None
    start = match.start()
    # Keep character window safely within 256 KB UTF-8 bytes before BeautifulSoup parsing.
    char_budget = 200_000
    sliced = html[start : min(len(html), start + char_budget)]
    while len(sliced.encode("utf-8", errors="ignore")) > GOVINFO_HTML_WINDOW_BYTES:
        sliced = sliced[: int(len(sliced) * 0.8)]
    return sliced


class OnDemandLegalFetcher:
    """Fetches missing structured federal provisions and related cases on demand and persists them."""

    def __init__(
        self,
        retriever: AsyncLegalEvidenceRetriever,
        *,
        settings: Settings | None = None,
        http_client: ResilientHttpClient | None = None,
        repository: AsyncLegalDocumentRepository | None = None,
    ) -> None:
        self._retriever = retriever
        self._settings = settings or getattr(retriever, "_settings", None) or get_settings()
        self._http_client = http_client
        self._repository = repository

    def _pool_key(self) -> int:
        pool = getattr(self._retriever, "_pool", None)
        return id(pool) if pool is not None else id(self._retriever)

    def _is_exact_primary_item(
        self, item: EvidenceItem, parsed: StructuredFederalCitation
    ) -> bool:
        if item.doc_type != DocType.FEDERAL_LAW:
            return False
        lower_cits = {c.lower() for c in parsed.candidate_citations}
        upper_ids = {cid.upper() for cid in parsed.candidate_canonical_ids}
        return (
            item.citation.lower() in lower_cits
            or item.canonical_id.upper() in upper_ids
        )

    async def _find_existing_primary(
        self, parsed: StructuredFederalCitation
    ) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
        items = await self._retriever.lookup_by_citation(
            parsed.canonical_citation,
            jurisdiction="US-FED",
            limit=6,
            include_full_text=True,
        )
        primary_items: list[EvidenceItem] = []
        related_cases: list[EvidenceItem] = []
        for item in items:
            if self._is_exact_primary_item(item, parsed):
                primary_items.append(item)
            elif item.doc_type == DocType.CASE:
                related_cases.append(item)
        return primary_items, related_cases

    async def _fetch_usc_primary(
        self,
        client: ResilientHttpClient,
        parsed: StructuredFederalCitation,
        errors: list[str],
    ) -> tuple[list[RawLegalRecord], bool]:
        """Fetch U.S. Code provision from Cornell LII (primary) or GovInfo USCODE (fallback).

        Returns (records, confirmed_not_found).
        """
        cornell_url = f"https://www.law.cornell.edu/uscode/text/{parsed.title}/{parsed.section}"
        cornell_404 = False
        transient_error = False

        try:
            resp = await client.get(
                cornell_url,
                timeout=PRIMARY_FETCH_TIMEOUT_SECONDS,
                raise_for_status=False,
            )
            if resp.status_code == 200:
                final_url = str(resp.url).split("?", 1)[0] or cornell_url
                rec = parse_cornell_usc_html(
                    resp.text,
                    title_num=parsed.title,
                    section=parsed.section,
                    page_url=final_url,
                    last_modified_header=resp.headers.get("Last-Modified"),
                )
                if rec is not None:
                    return [rec], False
                cornell_404 = True
            elif resp.status_code == 404:
                cornell_404 = True
            else:
                transient_error = True
                errors.append(
                    f"Cornell LII returned HTTP {resp.status_code} for {parsed.canonical_citation}"
                )
        except (HttpClientError, httpx.HTTPError, asyncio.TimeoutError) as exc:
            transient_error = True
            errors.append(f"Cornell LII fetch failed for {parsed.canonical_citation}: {exc}")

        # Fallback: GovInfo USCODE sitemap -> bounded <=10s title HTML fetch -> <=256KB pre-slice
        govinfo_absent = False
        try:
            idx_resp = await client.get(
                f"{GOVINFO_BASE}/sitemap/USCODE_sitemap_index.xml",
                timeout=PRIMARY_FETCH_TIMEOUT_SECONDS,
                raise_for_status=False,
            )
            if idx_resp.status_code != 200:
                if idx_resp.status_code == 404:
                    govinfo_absent = True
                else:
                    transient_error = True
                    errors.append(
                        f"GovInfo USCODE sitemap index returned HTTP {idx_resp.status_code}"
                    )
                return [], (cornell_404 and govinfo_absent and not transient_error)

            sitemaps = parse_sitemap_index(idx_resp.content)
            if not sitemaps:
                return [], False
            sitemaps.sort(key=lambda item: item[0], reverse=True)
            latest_sitemap_url = sitemaps[0][0]

            sm_resp = await client.get(
                latest_sitemap_url,
                timeout=PRIMARY_FETCH_TIMEOUT_SECONDS,
                raise_for_status=False,
            )
            if sm_resp.status_code != 200:
                if sm_resp.status_code == 404:
                    govinfo_absent = True
                else:
                    transient_error = True
                    errors.append(
                        f"GovInfo USCODE sitemap returned HTTP {sm_resp.status_code}"
                    )
                return [], (cornell_404 and govinfo_absent and not transient_error)

            entries = parse_urlset_sorted_desc(sm_resp.content)
            matched_pkg: tuple[str, str] | None = None
            for loc, lastmod in entries:
                m = _USCODE_TITLE_RE.search(loc)
                if m and int(m.group(2)) == parsed.title:
                    pkg_id = f"USCODE-{m.group(1)}-title{m.group(2)}"
                    matched_pkg = (pkg_id, lastmod)
                    break

            if matched_pkg is None:
                govinfo_absent = True
                return [], (cornell_404 and govinfo_absent and not transient_error)

            pkg_id, lastmod = matched_pkg
            eff_date, prec = _parse_date_flexible(lastmod[:10] if lastmod else None)
            if eff_date is None:
                year_m = _USCODE_TITLE_RE.search(pkg_id)
                if year_m:
                    eff_date = date(int(year_m.group(1)), 1, 1)
                    prec = DatePrecision.YEAR

            htm_url = f"{GOVINFO_BASE}/content/pkg/{pkg_id}/html/{pkg_id}.htm"
            htm_resp = await client.get(
                htm_url,
                headers={"Accept-Encoding": "gzip"},
                max_bytes=40 * 1024 * 1024,
                timeout=PRIMARY_FETCH_TIMEOUT_SECONDS,
                raise_for_status=False,
            )
            if htm_resp.status_code == 404:
                govinfo_absent = True
                return [], (cornell_404 and govinfo_absent and not transient_error)
            if htm_resp.status_code != 200:
                transient_error = True
                errors.append(
                    f"GovInfo USCODE HTML returned HTTP {htm_resp.status_code} for {pkg_id}"
                )
                return [], False

            window_html = _slice_uscode_html_window(htm_resp.text, section=parsed.section)
            if window_html is None:
                govinfo_absent = True
                return [], (cornell_404 and govinfo_absent and not transient_error)

            sections = await asyncio.to_thread(
                split_uscode_html,
                window_html,
                pkg_id=pkg_id,
                title_num=parsed.title,
                effective_date=eff_date,
                date_precision=prec,
                max_sections=2,
            )
            exact = [
                rec
                for rec in sections
                if rec.raw_identifier == f"uscode-{parsed.title}-sec-{parsed.section}"
            ]
            if exact:
                return [exact[0]], False
            if sections:
                return [sections[0]], False
            govinfo_absent = True
            return [], (cornell_404 and govinfo_absent and not transient_error)
        except (HttpClientError, httpx.HTTPError, asyncio.TimeoutError) as exc:
            transient_error = True
            errors.append(
                f"GovInfo USCODE fallback failed for {parsed.canonical_citation}: {exc}"
            )
            return [], False

    async def _get_ecfr_titles(
        self, client: ResilientHttpClient, state: _LoopFetcherState
    ) -> list[dict[str, Any]]:
        now = time.monotonic()
        if state.ecfr_titles_cache is not None:
            cached_at, titles = state.ecfr_titles_cache
            if (now - cached_at) < ECFR_TITLES_CACHE_TTL_SECONDS:
                return titles

        payload = await client.get_json(
            f"{ECFR_BASE_URL}/titles.json",
            timeout=PRIMARY_FETCH_TIMEOUT_SECONDS,
        )
        raw_titles = payload.get("titles") or []
        titles = [t for t in raw_titles if isinstance(t, dict)]
        state.ecfr_titles_cache = (now, titles)
        return titles

    async def _fetch_cfr_primary(
        self,
        client: ResilientHttpClient,
        parsed: StructuredFederalCitation,
        state: _LoopFetcherState,
        errors: list[str],
    ) -> tuple[list[RawLegalRecord], bool]:
        """Fetch C.F.R. provision from eCFR Versioner API (primary) or Cornell LII (fallback)."""
        ecfr_404 = False
        transient_error = False
        part_num = parsed.section if parsed.is_part else parsed.section.split(".", 1)[0]

        try:
            titles = await self._get_ecfr_titles(client, state)
            title_meta = next(
                (
                    item
                    for item in titles
                    if not item.get("reserved")
                    and str(item.get("number", "")).isdigit()
                    and int(item["number"]) == parsed.title
                ),
                None,
            )
            if title_meta is None:
                ecfr_404 = True
            else:
                version_date = str(
                    title_meta.get("up_to_date_as_of")
                    or title_meta.get("latest_issue_date")
                    or ""
                ).strip()
                title_name = str(title_meta.get("name") or f"Title {parsed.title}")
                eff_date = _parse_iso_date(
                    title_meta.get("latest_amended_on")
                ) or _parse_iso_date(version_date)

                if version_date:
                    xml_url = f"{ECFR_BASE_URL}/full/{version_date}/title-{parsed.title}.xml"
                    params: dict[str, Any] = {"part": part_num}
                    if not parsed.is_part:
                        params["section"] = parsed.section

                    resp = await client.get(
                        xml_url,
                        params=params,
                        headers={"Accept-Encoding": "gzip"},
                        timeout=PRIMARY_FETCH_TIMEOUT_SECONDS,
                        raise_for_status=False,
                    )
                    if resp.status_code == 200:
                        section_recs = parse_ecfr_xml(
                            resp.content,
                            title_number=parsed.title,
                            title_name=title_name,
                            part_number=part_num,
                            effective_date=eff_date,
                            date_precision=DatePrecision.DAY,
                        )
                        if parsed.is_part:
                            selected = section_recs[:MAX_CFR_PART_SECTIONS]
                            if selected:
                                overview_lines = [
                                    f"{rec.title}: {rec.content_text}"
                                    for rec in selected
                                ]
                                part_record = RawLegalRecord(
                                    jurisdiction="US-FED",
                                    doc_type=DocType.FEDERAL_LAW,
                                    doc_subtype="cfr",
                                    raw_identifier=f"cfr-title-{parsed.title}-part-{parsed.section}",
                                    citation=parsed.canonical_citation,
                                    title=f"{parsed.canonical_citation} ({title_name})",
                                    effective_or_decision_date=eff_date,
                                    date_precision=DatePrecision.DAY,
                                    source_name="ecfr",
                                    source_url=f"https://www.ecfr.gov/current/title-{parsed.title}/part-{parsed.section}",
                                    court_or_agency=f"Code of Federal Regulations Title {parsed.title} - {title_name}",
                                    content_text="\n\n".join(overview_lines),
                                    raw_metadata={
                                        "title_number": parsed.title,
                                        "title_name": title_name,
                                        "part_number": parsed.section,
                                        "is_part": True,
                                        "section_count": len(section_recs),
                                    },
                                )
                                return [part_record, *selected], False
                            ecfr_404 = True
                        else:
                            exact = [
                                rec
                                for rec in section_recs
                                if rec.raw_metadata.get("section_number") == parsed.section
                                or rec.citation == parsed.canonical_citation
                            ]
                            if exact:
                                return [exact[0]], False
                            ecfr_404 = True
                    elif resp.status_code == 404:
                        ecfr_404 = True
                    else:
                        transient_error = True
                        errors.append(
                            f"eCFR returned HTTP {resp.status_code} for {parsed.canonical_citation}"
                        )
        except (HttpClientError, httpx.HTTPError, asyncio.TimeoutError) as exc:
            transient_error = True
            errors.append(f"eCFR fetch failed for {parsed.canonical_citation}: {exc}")

        # Fallback: Cornell LII C.F.R.
        cornell_slug = f"part-{parsed.section}" if parsed.is_part else parsed.section
        cornell_url = f"https://www.law.cornell.edu/cfr/text/{parsed.title}/{cornell_slug}"
        cornell_404 = False
        try:
            resp = await client.get(
                cornell_url,
                timeout=PRIMARY_FETCH_TIMEOUT_SECONDS,
                raise_for_status=False,
            )
            if resp.status_code == 200:
                final_url = str(resp.url).split("?", 1)[0] or cornell_url
                rec = parse_cornell_cfr_html(
                    resp.text,
                    title_num=parsed.title,
                    section=parsed.section,
                    page_url=final_url,
                    last_modified_header=resp.headers.get("Last-Modified"),
                    is_part=parsed.is_part,
                )
                if rec is not None:
                    return [rec], False
                cornell_404 = True
            elif resp.status_code == 404:
                cornell_404 = True
            else:
                transient_error = True
                errors.append(
                    f"Cornell LII CFR returned HTTP {resp.status_code} for {parsed.canonical_citation}"
                )
        except (HttpClientError, httpx.HTTPError, asyncio.TimeoutError) as exc:
            transient_error = True
            errors.append(
                f"Cornell LII CFR fetch failed for {parsed.canonical_citation}: {exc}"
            )

        return [], (ecfr_404 and cornell_404 and not transient_error)

    async def _fetch_courtlistener_cases(
        self,
        client: ResilientHttpClient,
        parsed: StructuredFederalCitation,
        errors: list[str],
    ) -> list[RawLegalRecord]:
        q_str = (
            f'"{parsed.title} U.S.C. {parsed.section}"'
            if parsed.code_family == "usc"
            else f'"{parsed.title} C.F.R. {parsed.section}"'
        )
        params: dict[str, Any] = {"q": q_str, "type": "o", "page_size": 3}
        token = (self._settings.courtlistener_api_token or "").strip()
        headers: dict[str, str] | None = (
            {"Authorization": f"Token {token}"} if token else None
        )

        try:
            resp = await client.get(
                COURTLISTENER_SEARCH_URL,
                params=params,
                headers=headers,
                timeout=RELATED_CASES_TIMEOUT_SECONDS,
                raise_for_status=False,
            )
        except (HttpClientError, httpx.HTTPError, asyncio.TimeoutError) as exc:
            errors.append(f"CourtListener search failed: {exc}")
            return []

        if resp.status_code in (401, 403):
            logger.debug(
                "CourtListener search returned HTTP %d; skipping gracefully",
                resp.status_code,
            )
            return []
        if resp.status_code != 200:
            errors.append(f"CourtListener search returned HTTP {resp.status_code}")
            return []

        try:
            payload = resp.json()
        except ValueError as exc:
            errors.append(f"CourtListener returned invalid JSON: {exc}")
            return []

        records: list[RawLegalRecord] = []
        for hit in (payload.get("results") or [])[:3]:
            if not isinstance(hit, dict):
                continue
            case_name = normalize_inline_text(
                str(hit.get("caseName") or hit.get("case_name") or hit.get("title") or "")
            )
            if not case_name:
                continue

            cluster_id = hit.get("cluster_id") or hit.get("id")
            if cluster_id is not None and str(cluster_id).strip():
                raw_id = f"courtlistener-cluster-{str(cluster_id).strip()}"
            else:
                digest = hashlib.sha256(case_name.encode("utf-8")).hexdigest()[:12]
                raw_id = f"courtlistener-{digest}"

            raw_cit = hit.get("citation")
            citation = ""
            if isinstance(raw_cit, list):
                citation = next(
                    (normalize_inline_text(str(c)) for c in raw_cit if str(c).strip()),
                    "",
                )
            elif raw_cit is not None:
                citation = normalize_inline_text(str(raw_cit))

            docket_num = normalize_inline_text(
                str(hit.get("docketNumber") or hit.get("docket_number") or "")
            ) or None
            if not citation:
                citation = docket_num or case_name[:120]

            date_filed = parse_http_or_iso_date(
                hit.get("dateFiled") or hit.get("date_filed")
            )
            abs_url = str(hit.get("absolute_url") or hit.get("url") or "").strip()
            if abs_url.startswith("/"):
                source_url = f"https://www.courtlistener.com{abs_url}"
            elif abs_url.startswith("http"):
                source_url = abs_url
            elif cluster_id is not None:
                source_url = f"https://www.courtlistener.com/c/{cluster_id}/"
            else:
                source_url = "https://www.courtlistener.com/"

            court_name = normalize_inline_text(
                str(
                    hit.get("court")
                    or hit.get("court_citation_string")
                    or hit.get("court_id")
                    or ""
                )
            ) or "United States Federal Court"

            raw_snippet = hit.get("snippet") or ""
            if not raw_snippet and isinstance(hit.get("opinions"), list) and hit["opinions"]:
                first_op = hit["opinions"][0]
                if isinstance(first_op, dict):
                    raw_snippet = first_op.get("snippet") or ""
            clean_snippet = _strip_html_tags(str(raw_snippet))
            content_text = (
                clean_snippet
                or f"{case_name} ({citation}). Opinion citing {parsed.canonical_citation}."
            )

            records.append(
                RawLegalRecord(
                    jurisdiction="US-FED",
                    doc_type=DocType.CASE,
                    doc_subtype="federal_court_opinion",
                    raw_identifier=raw_id,
                    citation=citation,
                    docket_number=docket_num,
                    title=case_name,
                    effective_or_decision_date=date_filed,
                    date_precision=(
                        DatePrecision.DAY if date_filed else DatePrecision.ESTIMATED
                    ),
                    source_name="courtlistener",
                    source_url=source_url,
                    court_or_agency=court_name,
                    parties=_split_case_parties(case_name),
                    summary=clean_snippet[:500] or case_name,
                    content_text=content_text,
                    raw_metadata={
                        "cluster_id": cluster_id,
                        "referenced_citation": parsed.canonical_citation,
                    },
                )
            )
        return records

    async def _fetch_govinfo_search_cases(
        self,
        client: ResilientHttpClient,
        parsed: StructuredFederalCitation,
        errors: list[str],
    ) -> list[RawLegalRecord]:
        api_key = (self._settings.govinfo_api_key or "").strip()
        if not api_key:
            return []

        headers = {
            "X-Api-Key": api_key,
            "Content-Type": "application/json",
        }
        body = {
            "query": f'collection:USCOURTS AND "{parsed.canonical_citation}"',
            "pageSize": 3,
            "offsetMark": "*",
        }

        try:
            resp = await client.post(
                GOVINFO_SEARCH_URL,
                headers=headers,
                json=body,
                timeout=RELATED_CASES_TIMEOUT_SECONDS,
                raise_for_status=False,
            )
        except (HttpClientError, httpx.HTTPError, asyncio.TimeoutError) as exc:
            errors.append(f"GovInfo search failed: {exc}")
            return []

        if resp.status_code != 200:
            errors.append(f"GovInfo search returned HTTP {resp.status_code}")
            return []

        try:
            payload = resp.json()
        except ValueError as exc:
            errors.append(f"GovInfo search returned invalid JSON: {exc}")
            return []

        records: list[RawLegalRecord] = []
        for hit in (payload.get("results") or [])[:3]:
            if not isinstance(hit, dict):
                continue
            pkg_id = str(hit.get("packageId") or "").strip()
            granule_id = str(hit.get("granuleId") or "").strip()
            title = normalize_inline_text(str(hit.get("title") or ""))
            if not (pkg_id or title):
                continue

            raw_id = (granule_id or pkg_id).lower()
            if not raw_id:
                raw_id = f"govinfo-case-{hashlib.sha256(title.encode('utf-8')).hexdigest()[:12]}"
            case_title = title or pkg_id
            date_issued = parse_http_or_iso_date(hit.get("dateIssued"))

            if pkg_id and granule_id:
                detail_url = f"{GOVINFO_BASE}/app/details/{pkg_id}/{granule_id}"
            elif pkg_id:
                detail_url = f"{GOVINFO_BASE}/app/details/{pkg_id}"
            else:
                detail_url = f"{GOVINFO_BASE}/app/search"

            gov_author = hit.get("governmentAuthor")
            if isinstance(gov_author, list):
                court_name = normalize_inline_text(
                    " ".join(str(a) for a in gov_author if str(a).strip())
                )
            elif gov_author:
                court_name = normalize_inline_text(str(gov_author))
            else:
                court_name = "United States Federal Court"

            teaser = _strip_html_tags(
                str(hit.get("teaser") or hit.get("summary") or hit.get("description") or "")
            )
            content_text = (
                teaser
                or f"{case_title} ({court_name}). Federal court opinion citing {parsed.canonical_citation}."
            )

            records.append(
                RawLegalRecord(
                    jurisdiction="US-FED",
                    doc_type=DocType.CASE,
                    doc_subtype="federal_court_opinion",
                    raw_identifier=raw_id,
                    citation=pkg_id or case_title[:120],
                    title=case_title,
                    effective_or_decision_date=date_issued,
                    date_precision=(
                        DatePrecision.DAY if date_issued else DatePrecision.ESTIMATED
                    ),
                    source_name="govinfo_uscourts",
                    source_url=detail_url,
                    court_or_agency=court_name or "United States Federal Court",
                    parties=_split_case_parties(case_title),
                    summary=teaser[:500] or case_title,
                    content_text=content_text,
                    raw_metadata={
                        "package_id": pkg_id,
                        "granule_id": granule_id or None,
                        "referenced_citation": parsed.canonical_citation,
                    },
                )
            )
        return records

    async def _fetch_related_cases(
        self,
        client: ResilientHttpClient,
        parsed: StructuredFederalCitation,
        errors: list[str],
    ) -> list[RawLegalRecord]:
        """Best-effort concurrent related case law fetch bounded to <= 8s."""
        try:
            cl_res, gi_res = await asyncio.wait_for(
                asyncio.gather(
                    self._fetch_courtlistener_cases(client, parsed, errors),
                    self._fetch_govinfo_search_cases(client, parsed, errors),
                    return_exceptions=True,
                ),
                timeout=RELATED_CASES_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            errors.append("Related case law fetch timed out")
            return []

        cases: list[RawLegalRecord] = []
        for outcome in (cl_res, gi_res):
            if isinstance(outcome, Exception):
                errors.append(f"Related case law fetch error: {outcome}")
            elif isinstance(outcome, list):
                cases.extend(outcome)
        return cases

    async def resolve_or_fetch(self, citation: str) -> OnDemandFetchResult:
        """Resolve a structured federal citation from PostgreSQL or fetch and persist on demand."""
        parsed = parse_structured_federal_citation(citation)
        if parsed is None:
            return OnDemandFetchResult(citation=citation, fetched_from_source=False)

        # Fast DB-first check before acquiring loop-level locks.
        primary_items, related_cases = await self._find_existing_primary(parsed)
        if primary_items:
            return OnDemandFetchResult(
                citation=parsed.canonical_citation,
                fetched_from_source=False,
                primary_items=primary_items,
                related_cases=related_cases,
                official_urls=_dedupe_urls([item.source_url for item in primary_items]),
            )

        state = _get_loop_state()
        lock_key = (self._pool_key(), parsed.canonical_citation)

        cached_404_at = state.negative_cache.get(lock_key)
        if cached_404_at is not None:
            if (time.monotonic() - cached_404_at) < NEGATIVE_CACHE_TTL_SECONDS:
                return OnDemandFetchResult(
                    citation=parsed.canonical_citation,
                    fetched_from_source=False,
                    related_cases=related_cases,
                )
            state.negative_cache.pop(lock_key, None)

        lock = state.locks.get(lock_key)
        if lock is None:
            lock = asyncio.Lock()
            state.locks[lock_key] = lock

        async with lock:
            # Double-check DB and negative cache after acquiring single-flight lock.
            primary_items, related_cases = await self._find_existing_primary(parsed)
            if primary_items:
                return OnDemandFetchResult(
                    citation=parsed.canonical_citation,
                    fetched_from_source=False,
                    primary_items=primary_items,
                    related_cases=related_cases,
                    official_urls=_dedupe_urls([item.source_url for item in primary_items]),
                )

            cached_404_at = state.negative_cache.get(lock_key)
            if (
                cached_404_at is not None
                and (time.monotonic() - cached_404_at) < NEGATIVE_CACHE_TTL_SECONDS
            ):
                return OnDemandFetchResult(
                    citation=parsed.canonical_citation,
                    fetched_from_source=False,
                    related_cases=related_cases,
                )

            errors: list[str] = []
            owns_client = self._http_client is None
            client = self._http_client or ResilientHttpClient(
                timeout_seconds=min(self._settings.http_timeout_seconds, 15.0),
                max_retries=1,
            )

            try:
                primary_coro = (
                    self._fetch_usc_primary(client, parsed, errors)
                    if parsed.code_family == "usc"
                    else self._fetch_cfr_primary(client, parsed, state, errors)
                )
                cases_coro = self._fetch_related_cases(client, parsed, errors)
                (primary_raw, confirmed_not_found), case_raw = await asyncio.gather(
                    primary_coro, cases_coro
                )
            finally:
                if owns_client:
                    await client.aclose()

            if not primary_raw:
                if confirmed_not_found:
                    state.negative_cache[lock_key] = time.monotonic()
                return OnDemandFetchResult(
                    citation=parsed.canonical_citation,
                    fetched_from_source=False,
                    related_cases=related_cases,
                    errors=errors,
                )

            all_raw = [*primary_raw, *case_raw]
            norm_result = ValidationNormalizerAgent().normalize_batch(all_raw)
            for rej in norm_result.rejected:
                errors.append(
                    f"Normalization rejected {rej.get('raw_identifier')}: {rej.get('error')}"
                )

            if not norm_result.documents:
                return OnDemandFetchResult(
                    citation=parsed.canonical_citation,
                    fetched_from_source=False,
                    related_cases=related_cases,
                    errors=errors,
                )

            # Link canonical_citation post-normalization & pre-upsert so future lookups surface them.
            for doc in norm_result.documents:
                if parsed.canonical_citation not in doc.citations_referenced:
                    doc.citations_referenced.append(parsed.canonical_citation)

            repo = self._repository or AsyncLegalDocumentRepository(
                self._retriever._pool
            )
            await repo.upsert_batch(norm_result.documents)

            persisted_primary, persisted_cases = await self._find_existing_primary(parsed)
            official_urls = _dedupe_urls(
                [item.source_url for item in persisted_primary]
                + [str(rec.source_url) for rec in primary_raw]
            )

            return OnDemandFetchResult(
                citation=parsed.canonical_citation,
                fetched_from_source=True,
                primary_items=persisted_primary,
                related_cases=persisted_cases,
                official_urls=official_urls,
                errors=errors,
            )
