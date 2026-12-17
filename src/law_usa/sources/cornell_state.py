from __future__ import annotations

import logging
import re
from collections import deque
from datetime import date, datetime
from urllib.parse import urljoin, urldefrag

from bs4 import BeautifulSoup, Tag

from law_usa.agents.normalizer import parse_http_or_iso_date
from law_usa.agents.state_registry import StateRegistryEntry
from law_usa.models import ESTIMATED_FALLBACK_DATE, DatePrecision, DocType, RawLegalRecord
from law_usa.sources.http_client import ResilientHttpClient

logger = logging.getLogger(__name__)

CORNELL_BASE_URL = "https://www.law.cornell.edu"
MIN_BODY_CHARS = 80

_LEAF_HEADING_RE = re.compile(r"(?:§|\bSection\b|\bRule\b|\br\.\s*\d)", re.IGNORECASE)
_STUB_BODY_RE = re.compile(
    r"^(?:\[|\()?(?:Reserved|Repealed|Renumbered|Terminated|Vacated|Omitted)(?:\]|\))?\.?$",
    re.IGNORECASE,
)
_STUB_HEAD_RE = re.compile(
    r"(?:^|[-–—:\s\[])(?:Reserved|Repealed|Renumbered|Terminated|Vacated|Omitted)\]?\.?\s*$",
    re.IGNORECASE,
)
_CITATION_SPLIT_RE = re.compile(r"\s+[-–—]\s+")

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_MONTH_NAME_DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2}),\s*(\d{4})\b",
    re.IGNORECASE,
)
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_DASH_DATE_RE = re.compile(r"(?<![\d-])(\d{1,2})-(\d{1,2})-(\d{2,4})(?![\d-])")


def _valid_year(year: int) -> bool:
    max_year = datetime.now().year + 1
    return 1789 <= year <= max_year


def _make_valid_date(year: int, month: int, day: int) -> date | None:
    if not _valid_year(year):
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _expand_two_digit_year(yy: int) -> int:
    current_2d = datetime.now().year % 100
    return 2000 + yy if yy <= current_2d + 2 else 1900 + yy


def parse_dates_from_notes_text(text: str) -> date | None:
    """Extract the most relevant valid date from a Notes/History/Credits text block."""
    if not text or not text.strip():
        return None

    candidates: list[tuple[int, date]] = []  # (priority, date)

    def _priority_for_context(pos: int) -> int:
        window = text[max(0, pos - 30) : pos].lower()
        if "effective" in window or "eff." in window:
            return 3
        if "amend" in window or "filed" in window or "adopt" in window:
            return 2
        return 1

    for m in _ISO_DATE_RE.finditer(text):
        d = _make_valid_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d is not None:
            candidates.append((_priority_for_context(m.start()), d))

    for m in _MONTH_NAME_DATE_RE.finditer(text):
        month = _MONTH_MAP.get(m.group(1).lower())
        if month:
            d = _make_valid_date(int(m.group(3)), month, int(m.group(2)))
            if d is not None:
                candidates.append((_priority_for_context(m.start()), d))

    for m in _SLASH_DATE_RE.finditer(text):
        yr_raw = m.group(3)
        yr = _expand_two_digit_year(int(yr_raw)) if len(yr_raw) == 2 else int(yr_raw)
        d = _make_valid_date(yr, int(m.group(1)), int(m.group(2)))
        if d is not None:
            candidates.append((_priority_for_context(m.start()), d))

    for m in _DASH_DATE_RE.finditer(text):
        # Reject statutory citations like 24-30-202 (either invalid month/day or year < 1789)
        yr_raw = m.group(3)
        if len(yr_raw) == 2:
            yr = _expand_two_digit_year(int(yr_raw))
        elif len(yr_raw) == 4:
            yr = int(yr_raw)
        else:
            continue
        d = _make_valid_date(yr, int(m.group(1)), int(m.group(2)))
        if d is not None:
            candidates.append((_priority_for_context(m.start()), d))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][1]


def extract_cornell_notes_date(
    soup: BeautifulSoup, last_modified_header: str | None = None
) -> tuple[date, DatePrecision]:
    """Extract date strictly from Notes/History/Credits blocks, or deterministic Last-Modified/baseline."""
    notes_blocks = soup.select(
        "div.statereg-notes, div.statereg-note, div.notes, div.history, div.credits, section.notes"
    )
    notes_text = "\n".join(
        " ".join(block.get_text(" ", strip=True).split())
        for block in notes_blocks
        if block.get_text(strip=True)
    )
    parsed = parse_dates_from_notes_text(notes_text)
    if parsed is not None:
        return parsed, DatePrecision.DAY

    last_mod = parse_http_or_iso_date(last_modified_header)
    if last_mod is not None and _valid_year(last_mod.year):
        return last_mod, DatePrecision.ESTIMATED

    return ESTIMATED_FALLBACK_DATE, DatePrecision.ESTIMATED


def _extract_toc_containers(soup: BeautifulSoup) -> list[Tag]:
    """Return structural TOC containers excluding inline body/notes containers."""
    containers = soup.select("ol.toc, ul.toc, div.toc, ul.list-unstyled")
    filtered: list[Tag] = []
    for c in containers:
        if c.find_parent(
            class_=lambda cls: bool(
                cls
                and any(
                    bad in cls
                    for bad in (
                        "statereg-text",
                        "statereg-notes",
                        "statereg-note",
                        "notes",
                        "history",
                        "credits",
                        "region-bottom",
                        "toolbox",
                    )
                )
            )
        ):
            continue
        filtered.append(c)
    return filtered


def extract_cornell_toc_links(
    soup: BeautifulSoup, *, current_url: str, state_slug: str
) -> list[str]:
    """Extract child TOC URLs only from structural listing containers, ignoring inline citations."""
    prefix = f"/regulations/{state_slug}/"
    urls: list[str] = []
    seen: set[str] = set()

    containers = _extract_toc_containers(soup)
    if not containers:
        main = soup.select_one("#content, main, .region-content, article")
        if main is not None:
            containers = [main]

    for container in containers:
        for a in container.select("a[href]"):
            if a.find_parent(
                class_=lambda cls: bool(
                    cls
                    and any(
                        bad in cls
                        for bad in (
                            "statereg-text",
                            "statereg-notes",
                            "statereg-note",
                            "notes",
                            "history",
                            "credits",
                            "breadcrumb",
                            "toolbox",
                            "region-bottom",
                        )
                    )
                )
            ):
                continue
            href = (a.get("href") or "").strip()
            if not href or href.startswith("#"):
                continue
            resolved, _ = urldefrag(urljoin(current_url, href))
            resolved_clean = resolved.split("?", 1)[0].rstrip("/")
            if prefix not in resolved_clean:
                continue
            if resolved_clean == current_url.rstrip("/"):
                continue
            if resolved_clean not in seen:
                seen.add(resolved_clean)
                urls.append(resolved_clean)
    return urls


def is_cornell_leaf_page(soup: BeautifulSoup, toc_links: list[str]) -> bool:
    """Explicitly detect Cornell leaf regulation pages (never via URL prefix)."""
    if soup.select_one("div.statereg-text") is not None:
        return True
    h1 = soup.find("h1")
    h1_text = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""
    if h1_text and _LEAF_HEADING_RE.search(h1_text) and not toc_links:
        return True
    return False


def _is_stub_section(h1_text: str, body_text: str) -> bool:
    cleaned_body = body_text.strip()
    if len(cleaned_body) < MIN_BODY_CHARS:
        return True
    if _STUB_BODY_RE.match(cleaned_body):
        return True
    if _STUB_HEAD_RE.search(h1_text) and len(cleaned_body) < 400:
        return True
    return False


def _derive_citation_and_title(
    h1_text: str, *, state: StateRegistryEntry, page_url: str
) -> tuple[str, str]:
    cleaned = " ".join(h1_text.split())
    if cleaned:
        parts = _CITATION_SPLIT_RE.split(cleaned, maxsplit=1)
        if len(parts) == 2 and parts[0].strip():
            left = parts[0].strip()
            if re.search(r"(?:§|\br\.|\bRule\b|\bCode\b|\bRegs\b|\bAdmin\b)", left, re.I):
                return left, cleaned
        return cleaned, cleaned
    tail = page_url.rstrip("/").split("/")[-1]
    fallback_cit = f"{state.bluebook_prefix} Admin. Code ({tail})"
    return fallback_cit, fallback_cit


def parse_cornell_leaf_page(
    html: str,
    *,
    state: StateRegistryEntry,
    page_url: str,
    last_modified_header: str | None = None,
) -> tuple[RawLegalRecord | None, list[str], bool]:
    """
    Parse a Cornell LII page.

    Returns (record_or_None, child_toc_urls, is_leaf_page).
    """
    soup = BeautifulSoup(html, "lxml")
    toc_links = extract_cornell_toc_links(
        soup, current_url=page_url, state_slug=state.cornell_slug
    )
    is_leaf = is_cornell_leaf_page(soup, toc_links)
    if not is_leaf:
        return None, toc_links, False

    h1 = soup.find("h1")
    h1_text = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""

    body_el = soup.select_one("div.statereg-text")
    if body_el is None:
        # Fallback to active tab-pane or content container excluding notes/nav
        body_el = soup.select_one(".tab-pane.active, #content article, main article")
    if body_el is None:
        return None, toc_links, True

    body_text = "\n\n".join(
        " ".join(el.get_text(" ", strip=True).split())
        for el in body_el.find_all(["p", "div", "li"], recursive=False)
        if el.get_text(strip=True)
    ).strip()
    if not body_text:
        body_text = " ".join(body_el.get_text(" ", strip=True).split())

    if _is_stub_section(h1_text, body_text):
        # Even if a leaf-like container was a stub, still allow child TOC traversal if any
        return None, toc_links, True

    citation, title = _derive_citation_and_title(
        h1_text, state=state, page_url=page_url
    )
    eff_date, date_precision = extract_cornell_notes_date(
        soup, last_modified_header=last_modified_header
    )
    slug_tail = page_url.rstrip("/").split("/")[-1]
    raw_identifier = f"cornell-{state.code.lower()}-{slug_tail}"

    record = RawLegalRecord(
        jurisdiction=state.jurisdiction,
        doc_type=DocType.STATE_LAW,
        doc_subtype="state_regulation",
        raw_identifier=raw_identifier,
        citation=citation,
        title=title,
        effective_or_decision_date=eff_date,
        date_precision=date_precision,
        source_name="cornell_lii",
        source_url=page_url,
        court_or_agency=f"{state.name} Administrative Regulations",
        content_text=body_text,
        raw_metadata={
            "state_code": state.code,
            "cornell_slug": state.cornell_slug,
            "last_modified": last_modified_header,
        },
    )
    return record, toc_links, True


class CornellStateRegulationSource:
    """50-state binding administrative regulation collector backed by Cornell LII."""

    source_name: str = "cornell_lii"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def fetch_state(
        self,
        state: StateRegistryEntry,
        *,
        limit: int = 5,
        since_date: date | None = None,
    ) -> list[RawLegalRecord]:
        root_url = f"{CORNELL_BASE_URL}/regulations/{state.cornell_slug}"
        visited_urls: set[str] = set()
        queue: deque[str] = deque([root_url])
        records: list[RawLegalRecord] = []
        seen_ids: set[str] = set()

        max_probes = max(limit * 8, 25)
        probes = 0

        while queue and len(records) < limit and probes < max_probes:
            url = queue.popleft().rstrip("/")
            if url in visited_urls:
                continue
            visited_urls.add(url)
            probes += 1

            try:
                resp = await self._http.get(url)
            except Exception as exc:
                logger.warning("Cornell fetch failed for %s (%s): %s", state.code, url, exc)
                if probes == 1 and not records:
                    raise
                continue

            final_url = str(resp.url).split("?", 1)[0].rstrip("/")
            visited_urls.add(final_url)
            last_mod = resp.headers.get("Last-Modified")

            record, child_links, is_leaf = parse_cornell_leaf_page(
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

            # Enqueue child TOC links if not a section-headed leaf (or if still seeking records)
            h1_match = False
            if is_leaf and record is not None:
                h1_match = bool(_LEAF_HEADING_RE.search(record.title))

            if not h1_match:
                for child in reversed(child_links):
                    if child not in visited_urls:
                        queue.appendleft(child)

        return records[:limit]
