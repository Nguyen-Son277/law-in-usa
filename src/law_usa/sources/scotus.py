from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from law_usa.models import DatePrecision, DocType, RawLegalRecord
from law_usa.sources.govinfo import MAX_PDF_BYTES, MAX_PDF_PAGES, extract_pdf_text_sync
from law_usa.sources.http_client import HttpSizeLimitError, ResilientHttpClient

logger = logging.getLogger(__name__)

SCOTUS_BASE_URL = "https://www.supremecourt.gov"
# Modern Supreme Court Terms (2025 back through 2018)
SCOTUS_TERMS: tuple[str, ...] = ("25", "24", "23", "22", "21", "20", "19", "18")

_SCOTUS_DATE_RE = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\s*$")


def parse_scotus_date(value: str) -> date | None:
    """Parse SCOTUS slip opinion date such as '9/25/26' -> date(2026, 9, 25)."""
    m = _SCOTUS_DATE_RE.match(value or "")
    if not m:
        return None
    month, day, year_str = int(m.group(1)), int(m.group(2)), m.group(3)
    year = int(year_str)
    if len(year_str) == 2:
        year = 2000 + year if year <= 79 else 1900 + year
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _split_parties(case_name: str) -> list[str]:
    for sep in (" v. ", " vs. ", " v "):
        if sep in case_name:
            left, right = case_name.split(sep, 1)
            parts = [left.strip(), right.strip()]
            return [p for p in parts if p]
    return []


def parse_scotus_slip_table(
    html: str,
    *,
    term: str = "25",
    base_url: str = SCOTUS_BASE_URL,
) -> list[dict[str, Any]]:
    """Parse slip opinion listing HTML table rows into structured dicts."""
    if not html.strip():
        return []
    soup = BeautifulSoup(html, "lxml")
    entries: list[dict[str, Any]] = []

    for tr in soup.select("table tr"):
        tds = tr.find_all("td")
        if len(tds) < 4:
            continue
        cells = [" ".join(td.get_text(" ", strip=True).split()) for td in tds]
        r_num = cells[0]
        date_str = cells[1]
        docket = cells[2]
        name = cells[3]
        justice = cells[4] if len(cells) > 4 else ""
        citation = cells[5] if len(cells) > 5 else ""

        parsed_date = parse_scotus_date(date_str)
        if parsed_date is None or not name:
            continue

        pdf_href: str | None = None
        for a in tr.select("a[href]"):
            href = (a.get("href") or "").strip()
            if href.lower().endswith(".pdf"):
                pdf_href = urljoin(f"{base_url}/opinions/slipopinion/{term}", href)
                break

        entries.append(
            {
                "term": term,
                "r_num": r_num,
                "decision_date": parsed_date,
                "docket": docket,
                "name": name,
                "justice": justice,
                "citation": citation or f"SCOTUS Docket No. {docket or r_num}",
                "pdf_url": pdf_href,
            }
        )
    return entries


class SCOTUSSlipOpinionSource:
    """Adapter for US Supreme Court slip opinions (HTML table + PDF extraction across Terms 18–25)."""

    source_name: str = "scotus"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def _fetch_single_opinion(
        self,
        item: dict[str, Any],
        *,
        term: str,
        list_url: str,
        raw_id: str,
        sem: asyncio.Semaphore,
    ) -> RawLegalRecord:
        async with sem:
            dec_date: date = item["decision_date"]
            docket = item["docket"]
            r_num = item["r_num"]
            pdf_url = item.get("pdf_url")
            pdf_text = ""
            if pdf_url:
                try:
                    pdf_bytes = await self._http.get_bytes(
                        pdf_url, max_bytes=MAX_PDF_BYTES
                    )
                    pdf_text = await asyncio.to_thread(
                        extract_pdf_text_sync, pdf_bytes, max_pages=MAX_PDF_PAGES
                    )
                except HttpSizeLimitError as exc:
                    logger.info("Skipping oversized SCOTUS PDF %s: %s", pdf_url, exc)
                except Exception as exc:
                    logger.debug(
                        "SCOTUS PDF fetch/parse failed for %s: %s", pdf_url, exc
                    )

            fallback_text = (
                f"Supreme Court of the United States Slip Opinion: {item['name']} "
                f"({item['citation']}), Docket No. {docket}, decided {dec_date.isoformat()}."
            )
            content_text = pdf_text or fallback_text

            return RawLegalRecord(
                jurisdiction="US-FED",
                doc_type=DocType.CASE,
                doc_subtype="scotus_opinion",
                raw_identifier=raw_id,
                citation=item["citation"],
                docket_number=docket or None,
                title=item["name"],
                effective_or_decision_date=dec_date,
                date_precision=DatePrecision.DAY,
                source_name="scotus",
                source_url=pdf_url or list_url,
                court_or_agency="Supreme Court of the United States",
                parties=_split_parties(item["name"]),
                summary=fallback_text,
                content_text=content_text,
                raw_metadata={
                    "term": term,
                    "slip_number": r_num,
                    "justice": item["justice"],
                    "pdf_url": pdf_url,
                    "used_pdf_fallback": not bool(pdf_text),
                },
            )

    async def fetch(
        self,
        *,
        limit: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
        existing_ids: set[str] | None = None,
        batch_callback: Callable[[Sequence[RawLegalRecord]], Awaitable[None]] | None = None,
    ) -> list[RawLegalRecord]:
        records: list[RawLegalRecord] = []
        seen_ids: set[str] = set()
        sem = asyncio.Semaphore(4)

        for term in SCOTUS_TERMS:
            if len(records) >= limit:
                break
            # Skip terms strictly older than since_date (e.g. OT 2018 ends in June 2019)
            term_end_year = 2000 + int(term) + 1
            if since_date is not None and term_end_year < since_date.year:
                continue

            list_url = f"{SCOTUS_BASE_URL}/opinions/slipopinion/{term}"
            try:
                resp = await self._http.get(list_url)
            except Exception as exc:
                logger.warning("SCOTUS term %s listing fetch failed: %s", term, exc)
                continue

            entries = parse_scotus_slip_table(resp.text, term=term)
            eligible: list[tuple[dict[str, Any], str]] = []
            for item in entries:
                dec_date: date = item["decision_date"]
                if since_date is not None and dec_date < since_date:
                    continue
                if until_date is not None and dec_date > until_date:
                    continue
                docket = item["docket"]
                r_num = item["r_num"]
                raw_id = f"scotus-{term}-{r_num}-{docket}".strip("-").lower()
                if raw_id in seen_ids:
                    continue
                if existing_ids and raw_id in existing_ids:
                    continue
                seen_ids.add(raw_id)
                eligible.append((item, raw_id))

            for chunk_start in range(0, len(eligible), 8):
                if len(records) >= limit:
                    break
                remaining = limit - len(records)
                sub = eligible[chunk_start : chunk_start + min(8, remaining)]
                batch = list(
                    await asyncio.gather(
                        *(
                            self._fetch_single_opinion(
                                item,
                                term=term,
                                list_url=list_url,
                                raw_id=raw_id,
                                sem=sem,
                            )
                            for item, raw_id in sub
                        )
                    )
                )
                if batch:
                    if batch_callback is not None:
                        await batch_callback(batch)
                    records.extend(batch)

        return records[:limit]
