from __future__ import annotations

import email.utils
import logging
import re
from datetime import date, datetime

from bs4 import BeautifulSoup, Tag

from law_usa.models import ESTIMATED_FALLBACK_DATE, DatePrecision, DocType, RawLegalRecord
from law_usa.sources.cornell_state import parse_dates_from_notes_text

logger = logging.getLogger(__name__)

MIN_FEDERAL_BODY_CHARS = 40

_NOT_FOUND_RE = re.compile(
    r"\b(?:404|page not found|not found|access denied)\b",
    re.IGNORECASE,
)
_STUB_BODY_RE = re.compile(
    r"^(?:\[|\()?(?:Reserved|Repealed|Renumbered|Terminated|Vacated|Omitted)(?:\]|\))?\.?$",
    re.IGNORECASE,
)
_NOISE_CLASSES = frozenset(
    {
        "breadcrumb",
        "breadcrumbs",
        "toolbox",
        "region-bottom",
        "sibling-nav",
        "d-print-none",
        "nav-tabs",
        "visually-hidden",
        "sr-only",
    }
)


def _valid_year(year: int) -> bool:
    return 1789 <= year <= datetime.now().year + 1


def _parse_http_or_iso_date(value: str | None) -> date | None:
    if not value or not value.strip():
        return None
    cleaned = value.strip()
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        pass
    try:
        return email.utils.parsedate_to_datetime(cleaned).date()
    except (TypeError, ValueError):
        return None


def _extract_effective_date(
    soup: BeautifulSoup, last_modified_header: str | None = None
) -> tuple[date, DatePrecision]:
    """Extract date from Cornell notes/credits blocks or HTTP Last-Modified header."""
    notes_blocks = soup.select(
        "div.notes, div.source-credit, div.statutory-notes, div.amendments, "
        "div.effective-date, div.history, div.credits, section.notes, "
        "div.statereg-notes, div.statereg-note, .tab-pane#notes"
    )
    notes_text = "\n".join(
        " ".join(block.get_text(" ", strip=True).split())
        for block in notes_blocks
        if block.get_text(strip=True)
    )
    parsed = parse_dates_from_notes_text(notes_text)
    if parsed is not None:
        return parsed, DatePrecision.DAY

    last_mod = _parse_http_or_iso_date(last_modified_header)
    if last_mod is not None and _valid_year(last_mod.year):
        return last_mod, DatePrecision.ESTIMATED

    return ESTIMATED_FALLBACK_DATE, DatePrecision.ESTIMATED


def _strip_noise(container: Tag, *, strip_h1: bool = False) -> None:
    """Remove non-body navigation, scripts, styles, and UI chrome from container."""
    tags_to_remove = ["script", "style", "nav", "header", "footer", "noscript", "aside"]
    if strip_h1:
        tags_to_remove.append("h1")
    for bad in container.find_all(tags_to_remove):
        bad.decompose()

    for el in list(container.find_all(True)):
        if el.attrs is None:
            continue
        classes = el.get("class") or []
        if any(
            bad_cls in cls.lower()
            for cls in classes
            for bad_cls in _NOISE_CLASSES
        ):
            el.decompose()


def _extract_body_text(container: Tag) -> str:
    """Extract clean paragraph-separated statutory/regulatory body text from a container."""
    full_collapsed = " ".join(container.get_text(" ", strip=True).split()).strip()
    if not full_collapsed:
        return ""

    blocks: list[str] = []
    seen: set[str] = set()
    for el in container.find_all(["p", "li"], recursive=True):
        txt = " ".join(el.get_text(" ", strip=True).split())
        if txt and txt not in seen:
            seen.add(txt)
            blocks.append(txt)

    if blocks:
        joined = "\n\n".join(blocks).strip()
        if len(joined) >= int(0.85 * len(full_collapsed)):
            return joined

    return full_collapsed


def _select_and_extract_body(
    soup: BeautifulSoup, selectors: tuple[str, ...], *, h1_text: str
) -> str:
    for selector in selectors:
        el = soup.select_one(selector)
        if el is None:
            continue
        strip_h1 = selector in ("#content", "main", "article")
        _strip_noise(el, strip_h1=strip_h1)
        body_text = _extract_body_text(el)
        if h1_text and body_text.startswith(h1_text):
            body_text = body_text[len(h1_text) :].strip()
        if body_text:
            return body_text
    return ""


def _is_invalid_or_stub(h1_text: str, body_text: str) -> bool:
    cleaned = body_text.strip()
    if len(cleaned) < MIN_FEDERAL_BODY_CHARS:
        return True
    if _STUB_BODY_RE.match(cleaned):
        return True
    if h1_text and _NOT_FOUND_RE.search(h1_text) and len(cleaned) < 500:
        return True
    if _NOT_FOUND_RE.match(cleaned) and len(cleaned) < 300:
        return True
    return False


def parse_cornell_usc_html(
    html: str,
    *,
    title_num: int,
    section: str,
    page_url: str,
    last_modified_header: str | None = None,
) -> RawLegalRecord | None:
    """Parse a Cornell LII U.S. Code section page into a RawLegalRecord or None."""
    if not html or not html.strip():
        return None

    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    h1_text = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""

    # Extract dates before decomposing noise elements inside the DOM.
    eff_date, date_precision = _extract_effective_date(
        soup, last_modified_header=last_modified_header
    )

    body_text = _select_and_extract_body(
        soup,
        (
            ".tab-pane.active .text",
            "div.section",
            "div.statutory-body",
            ".tab-pane.active",
            "#content",
            "main",
            "article",
        ),
        h1_text=h1_text,
    )
    if _is_invalid_or_stub(h1_text, body_text):
        return None

    citation = f"{title_num} U.S.C. § {section}"
    title = h1_text or citation

    return RawLegalRecord(
        jurisdiction="US-FED",
        doc_type=DocType.FEDERAL_LAW,
        doc_subtype="us_code",
        raw_identifier=f"uscode-{title_num}-sec-{section}",
        citation=citation,
        title=title,
        effective_or_decision_date=eff_date,
        date_precision=date_precision,
        source_name="cornell_lii",
        source_url=page_url,
        court_or_agency=f"United States Code Title {title_num}",
        content_text=body_text,
        raw_metadata={
            "title_number": title_num,
            "section_number": section,
            "official_govinfo_url": f"https://www.govinfo.gov/app/details/USCODE-2024-title{title_num}",
            "last_modified": last_modified_header,
        },
    )


def parse_cornell_cfr_html(
    html: str,
    *,
    title_num: int,
    section: str,
    page_url: str,
    last_modified_header: str | None = None,
    is_part: bool = False,
) -> RawLegalRecord | None:
    """Parse a Cornell LII C.F.R. section or part page into a RawLegalRecord or None."""
    if not html or not html.strip():
        return None

    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    h1_text = " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""

    eff_date, date_precision = _extract_effective_date(
        soup, last_modified_header=last_modified_header
    )

    body_text = _select_and_extract_body(
        soup,
        (
            "div.section",
            "div.div8",
            ".tab-pane.active .text",
            ".tab-pane.active",
            "#content",
            "main",
            "article",
        ),
        h1_text=h1_text,
    )
    if _is_invalid_or_stub(h1_text, body_text):
        return None

    if is_part:
        raw_identifier = f"cfr-title-{title_num}-part-{section}"
        citation = f"{title_num} C.F.R. Part {section}"
    else:
        raw_identifier = f"cfr-title-{title_num}-sec-{section}"
        citation = f"{title_num} C.F.R. § {section}"

    title = h1_text or citation

    return RawLegalRecord(
        jurisdiction="US-FED",
        doc_type=DocType.FEDERAL_LAW,
        doc_subtype="cfr",
        raw_identifier=raw_identifier,
        citation=citation,
        title=title,
        effective_or_decision_date=eff_date,
        date_precision=date_precision,
        source_name="cornell_lii",
        source_url=page_url,
        court_or_agency=f"Code of Federal Regulations Title {title_num}",
        content_text=body_text,
        raw_metadata={
            "title_number": title_num,
            "section_number": section,
            "is_part": is_part,
            "last_modified": last_modified_header,
        },
    )
