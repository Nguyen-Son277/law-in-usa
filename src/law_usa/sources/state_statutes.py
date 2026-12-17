from __future__ import annotations

import logging
import re
from collections import deque
from datetime import date
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from law_usa.agents.normalizer import parse_http_or_iso_date
from law_usa.agents.state_registry import StateRegistryEntry
from law_usa.models import ESTIMATED_FALLBACK_DATE, DatePrecision, DocType, RawLegalRecord
from law_usa.sources.http_client import ResilientHttpClient

logger = logging.getLogger(__name__)

MIN_STATUTE_BODY_CHARS = 60
_SECTION_INDICATOR_RE = re.compile(r"(?:§|\bsection\b|\bsec\.\s*\d)", re.IGNORECASE)
_VERIFIED_DATE_RE = re.compile(
    r"(?:Verified|Accessed|Updated):\s*([A-Za-z]+\.?\s+\d{1,2},\s*\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)


def parse_public_law_page(
    html: str,
    *,
    state: StateRegistryEntry,
    page_url: str,
    last_modified_header: str | None = None,
) -> tuple[RawLegalRecord | None, list[str]]:
    """Parse a *.public.law page into an optional RawLegalRecord and child TOC URLs."""
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    h1_text = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""

    # Leaf detection on Public.Law: section.non-meta / section.level-0 present
    body_sections = soup.select("section.non-meta, section.level-0")
    body_parts = [
        " ".join(sec.get_text(" ", strip=True).split())
        for sec in body_sections
        if sec.get_text(strip=True)
    ]
    body_text = "\n\n".join(body_parts).strip()

    parsed_url = urlparse(page_url)
    base_host = f"{parsed_url.scheme}://{parsed_url.netloc}"

    # Extract child links from main content area, excluding navbar/sidebar/footer
    child_links: list[str] = []
    seen_links: set[str] = set()
    for a in soup.select("a[href]"):
        if a.find_parent(
            class_=lambda cls: bool(
                cls
                and any(
                    bad in cls
                    for bad in ("navbar", "sibling-nav", "d-print-none", "footer", "breadcrumb")
                )
            )
        ):
            continue
        href = (a.get("href") or "").strip()
        if not href or href.startswith("#") or href.startswith("mailto:"):
            continue
        resolved, _ = urldefrag(urljoin(page_url, href))
        resolved_clean = resolved.split("?", 1)[0].rstrip("/")
        p = urlparse(resolved_clean)
        if p.netloc and p.netloc != parsed_url.netloc:
            continue
        if not (
            p.path.startswith("/codes/")
            or p.path.startswith("/statutes/")
            or p.path.startswith("/laws/")
        ):
            continue
        if any(
            skip in p.path
            for skip in ("latest-updates", "information-about-updates", "sign_in", "pricing")
        ):
            continue
        if resolved_clean == page_url.rstrip("/") or resolved_clean == base_host:
            continue
        if resolved_clean not in seen_links:
            seen_links.add(resolved_clean)
            child_links.append(resolved_clean)

    is_leaf = bool(body_sections) and len(body_text) >= MIN_STATUTE_BODY_CHARS
    if not is_leaf and h1_text and _SECTION_INDICATOR_RE.search(h1_text):
        # Fallback if fixture uses <article> or <p> without section.non-meta class
        article = soup.select_one("article, .section-body, main")
        if article is not None:
            candidate = " ".join(article.get_text(" ", strip=True).split())
            if len(candidate) >= MIN_STATUTE_BODY_CHARS:
                body_text = candidate
                is_leaf = True

    if not is_leaf:
        return None, child_links

    # Extract Verified date or Last-Modified
    full_page_text = soup.get_text(" ", strip=True)
    eff_date: date | None = None
    prec = DatePrecision.ESTIMATED
    m_ver = _VERIFIED_DATE_RE.search(full_page_text)
    if m_ver:
        from law_usa.sources.cornell_state import parse_dates_from_notes_text

        eff_date = parse_dates_from_notes_text(m_ver.group(1))
        if eff_date is not None:
            prec = DatePrecision.DAY

    if eff_date is None:
        eff_date = parse_http_or_iso_date(last_modified_header) or ESTIMATED_FALLBACK_DATE
        prec = DatePrecision.ESTIMATED

    slug_tail = parsed_url.path.rstrip("/").split("/")[-1]
    citation = h1_text or f"{state.bluebook_prefix} Stat. ({slug_tail})"
    if state.bluebook_prefix.rstrip(".") not in citation:
        citation = f"{state.bluebook_prefix} {citation}"

    record = RawLegalRecord(
        jurisdiction=state.jurisdiction,
        doc_type=DocType.STATE_LAW,
        doc_subtype="state_statute",
        raw_identifier=f"publiclaw-{state.code.lower()}-{slug_tail}",
        citation=citation,
        title=h1_text or citation,
        effective_or_decision_date=eff_date,
        date_precision=prec,
        source_name="public_law",
        source_url=page_url,
        court_or_agency=f"{state.name} State Legislature",
        content_text=body_text,
        raw_metadata={
            "state_code": state.code,
            "last_modified": last_modified_header,
        },
    )
    return record, child_links


class PublicLawStatuteSource:
    """State statutory code adapter for Public.Law supported states."""

    source_name: str = "public_law"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def fetch_state(
        self,
        state: StateRegistryEntry,
        *,
        limit: int = 5,
        since_date: date | None = None,
    ) -> list[RawLegalRecord]:
        if not state.public_law_url:
            return []

        visited: set[str] = set()
        queue: deque[str] = deque([state.public_law_url.rstrip("/")])
        records: list[RawLegalRecord] = []
        seen_ids: set[str] = set()
        max_probes = max(limit * 8, 25)
        probes = 0

        while queue and len(records) < limit and probes < max_probes:
            url = queue.popleft().rstrip("/")
            if url in visited:
                continue
            visited.add(url)
            probes += 1

            try:
                resp = await self._http.get(url)
            except Exception as exc:
                logger.warning("Public.Law fetch failed for %s (%s): %s", state.code, url, exc)
                continue

            final_url = str(resp.url).split("?", 1)[0].rstrip("/")
            visited.add(final_url)
            last_mod = resp.headers.get("Last-Modified")

            record, child_links = parse_public_law_page(
                resp.text,
                state=state,
                page_url=final_url,
                last_modified_header=last_mod,
            )
            if record is not None:
                if (
                    since_date is None
                    or record.effective_or_decision_date is None
                    or record.effective_or_decision_date >= since_date
                ):
                    if record.raw_identifier not in seen_ids:
                        seen_ids.add(record.raw_identifier)
                        records.append(record)
            else:
                for child in reversed(child_links):
                    if child not in visited:
                        queue.appendleft(child)

        return records[:limit]


def parse_onecle_page(
    html: str,
    *,
    state: StateRegistryEntry,
    page_url: str,
    last_modified_header: str | None = None,
) -> tuple[RawLegalRecord | None, list[str]]:
    """Parse a law.onecle.com state statute page into an optional RawLegalRecord and child links."""
    if not state.onecle_slug:
        return None, []

    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    h1_text = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""

    state_prefix = f"/{state.onecle_slug}/"
    parsed_url = urlparse(page_url)

    child_links: list[str] = []
    seen_links: set[str] = set()
    for a in soup.select("a[href]"):
        if a.find_parent(["nav", "header", "footer"]):
            continue
        href = (a.get("href") or "").strip()
        if not href or href.startswith("#") or href.startswith("//"):
            continue
        resolved, _ = urldefrag(urljoin(page_url, href))
        resolved_clean = resolved.split("?", 1)[0]
        p = urlparse(resolved_clean)
        if p.netloc and "onecle.com" not in p.netloc:
            continue
        if not p.path.startswith(state_prefix):
            continue
        if resolved_clean.rstrip("/") == page_url.rstrip("/"):
            continue
        if resolved_clean not in seen_links:
            seen_links.add(resolved_clean)
            child_links.append(resolved_clean)

    is_index = page_url.rstrip("/").endswith("index.html") or page_url.rstrip("/").endswith(
        f"/{state.onecle_slug}"
    )
    if is_index:
        return None, child_links

    # Extract body paragraphs outside navbar/footer
    paragraphs: list[str] = []
    for p_el in soup.select("p"):
        if p_el.find_parent(["nav", "header", "footer"]):
            continue
        txt = " ".join(p_el.get_text(" ", strip=True).split())
        if txt:
            paragraphs.append(txt)

    body_text = "\n\n".join(paragraphs).strip()
    if len(body_text) < MIN_STATUTE_BODY_CHARS:
        return None, child_links

    eff_date = parse_http_or_iso_date(last_modified_header) or ESTIMATED_FALLBACK_DATE
    slug_tail = parsed_url.path.rstrip("/").split("/")[-1].removesuffix(".html")

    # Derive compact citation from h1 (e.g., "... - Section 1-1-1 - Meaning...")
    sec_m = re.search(r"(?:Section|§)\s*([0-9A-Za-z.:-]+)", h1_text, re.IGNORECASE)
    if sec_m:
        citation = f"{state.bluebook_prefix} Code § {sec_m.group(1)}"
    else:
        citation = f"{state.bluebook_prefix} Code ({slug_tail})"

    record = RawLegalRecord(
        jurisdiction=state.jurisdiction,
        doc_type=DocType.STATE_LAW,
        doc_subtype="state_statute",
        raw_identifier=f"onecle-{state.code.lower()}-{slug_tail}",
        citation=citation,
        title=h1_text or citation,
        effective_or_decision_date=eff_date,
        date_precision=DatePrecision.ESTIMATED,
        source_name="onecle",
        source_url=page_url,
        court_or_agency=f"{state.name} State Statutes",
        content_text=body_text,
        raw_metadata={
            "state_code": state.code,
            "onecle_slug": state.onecle_slug,
            "last_modified": last_modified_header,
        },
    )
    return record, child_links


class OnecleStatuteSource:
    """State statutory code adapter for 22 Onecle-covered states."""

    source_name: str = "onecle"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def fetch_state(
        self,
        state: StateRegistryEntry,
        *,
        limit: int = 5,
        since_date: date | None = None,
    ) -> list[RawLegalRecord]:
        if not state.onecle_slug:
            return []

        root_url = f"https://law.onecle.com/{state.onecle_slug}/"
        visited: set[str] = set()
        queue: deque[str] = deque([root_url])
        records: list[RawLegalRecord] = []
        seen_ids: set[str] = set()
        max_probes = max(limit * 8, 25)
        probes = 0

        while queue and len(records) < limit and probes < max_probes:
            url = queue.popleft()
            norm_url = url.rstrip("/")
            if norm_url in visited:
                continue
            visited.add(norm_url)
            probes += 1

            try:
                resp = await self._http.get(url)
            except Exception as exc:
                logger.warning("Onecle fetch failed for %s (%s): %s", state.code, url, exc)
                continue

            final_url = str(resp.url).split("?", 1)[0]
            visited.add(final_url.rstrip("/"))
            last_mod = resp.headers.get("Last-Modified")

            record, child_links = parse_onecle_page(
                resp.text,
                state=state,
                page_url=final_url,
                last_modified_header=last_mod,
            )
            if record is not None:
                if (
                    since_date is None
                    or record.effective_or_decision_date is None
                    or record.effective_or_decision_date >= since_date
                ):
                    if record.raw_identifier not in seen_ids:
                        seen_ids.add(record.raw_identifier)
                        records.append(record)
            else:
                for child in reversed(child_links):
                    if child.rstrip("/") not in visited:
                        queue.appendleft(child)

        return records[:limit]


class OpenStatesSource:
    """Optional OpenStates API v3 legislation adapter when OPENSTATES_API_KEY is configured."""

    source_name: str = "openstates"

    def __init__(self, http_client: ResilientHttpClient, api_key: str) -> None:
        self._http = http_client
        self._api_key = api_key

    async def fetch_state(
        self,
        state: StateRegistryEntry,
        *,
        limit: int = 5,
        since_date: date | None = None,
    ) -> list[RawLegalRecord]:
        if not self._api_key:
            return []
        params: dict[str, Any] = {
            "jurisdiction": state.name,
            "per_page": min(max(limit, 1), 20),
            "sort": "latest_action_desc",
        }
        if since_date is not None:
            params["action_since"] = since_date.isoformat()

        payload = await self._http.get_json(
            "https://v3.openstates.org/bills",
            headers={"X-API-KEY": self._api_key},
            params=params,
        )
        results = payload.get("results") or []
        records: list[RawLegalRecord] = []
        for bill in results[:limit]:
            if not isinstance(bill, dict):
                continue
            ident = str(bill.get("identifier") or "").strip()
            title = str(bill.get("title") or "").strip()
            if not ident or not title:
                continue
            action_date = parse_http_or_iso_date(bill.get("latest_action_date"))
            abstracts = [
                str(a.get("abstract") or "").strip()
                for a in (bill.get("abstracts") or [])
                if isinstance(a, dict)
            ]
            content_parts = [p for p in abstracts if p]
            if bill.get("latest_action_description"):
                content_parts.append(
                    f"Latest action: {bill['latest_action_description']}"
                )
            content_text = "\n\n".join(content_parts) or title
            session = str(bill.get("session") or "current").strip()
            url = str(
                bill.get("openstates_url") or f"https://openstates.org/{state.code.lower()}/bills/{session}/{ident}/"
            )
            records.append(
                RawLegalRecord(
                    jurisdiction=state.jurisdiction,
                    doc_type=DocType.STATE_LAW,
                    doc_subtype="state_statute",
                    raw_identifier=f"openstates-{state.code.lower()}-{session}-{ident}",
                    citation=f"{state.bluebook_prefix} {ident} ({session})",
                    title=title,
                    effective_or_decision_date=action_date,
                    date_precision=DatePrecision.DAY
                    if action_date
                    else DatePrecision.ESTIMATED,
                    source_name="openstates",
                    source_url=url,
                    court_or_agency=f"{state.name} Legislature",
                    content_text=content_text,
                    raw_metadata={"bill_id": bill.get("id"), "session": session},
                )
            )
        return records


class StateStatuteSource:
    """Facade combining Public.Law, Onecle, and optional OpenStates for state statutes."""

    source_name: str = "state_statutes"

    def __init__(
        self,
        http_client: ResilientHttpClient,
        *,
        openstates_api_key: str | None = None,
    ) -> None:
        self._public_law = PublicLawStatuteSource(http_client)
        self._onecle = OnecleStatuteSource(http_client)
        self._openstates = (
            OpenStatesSource(http_client, openstates_api_key)
            if openstates_api_key
            else None
        )

    async def fetch_state(
        self,
        state: StateRegistryEntry,
        *,
        limit: int = 5,
        since_date: date | None = None,
    ) -> list[RawLegalRecord]:
        records: list[RawLegalRecord] = []

        if state.public_law_url:
            try:
                pl_records = await self._public_law.fetch_state(
                    state, limit=limit, since_date=since_date
                )
                records.extend(pl_records)
            except Exception as exc:
                logger.warning("PublicLaw adapter error for %s: %s", state.code, exc)

        if len(records) < limit and state.onecle_slug:
            try:
                remaining = limit - len(records)
                oc_records = await self._onecle.fetch_state(
                    state, limit=remaining, since_date=since_date
                )
                records.extend(oc_records)
            except Exception as exc:
                logger.warning("Onecle adapter error for %s: %s", state.code, exc)

        if len(records) < limit and self._openstates is not None:
            try:
                remaining = limit - len(records)
                os_records = await self._openstates.fetch_state(
                    state, limit=remaining, since_date=since_date
                )
                records.extend(os_records)
            except Exception as exc:
                logger.warning("OpenStates adapter error for %s: %s", state.code, exc)

        return records[:limit]
