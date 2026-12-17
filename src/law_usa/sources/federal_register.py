from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from typing import Any

from bs4 import BeautifulSoup

from law_usa.models import DatePrecision, DocType, RawLegalRecord
from law_usa.sources.http_client import ResilientHttpClient

logger = logging.getLogger(__name__)

FEDERAL_REGISTER_API = "https://www.federalregister.gov/api/v1"


def _parse_iso_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def extract_body_html_text(html: str) -> str:
    """Extract clean readable text from Federal Register body_html_url document."""
    if not html.strip():
        return ""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    paragraphs = [
        " ".join(el.get_text(" ", strip=True).split())
        for el in soup.select("p, h1, h2, h3, h4, li, blockquote")
    ]
    paragraphs = [p for p in paragraphs if p]
    if paragraphs:
        return "\n\n".join(paragraphs)
    return " ".join(soup.get_text(" ", strip=True).split())


def parse_federal_register_detail(
    detail: dict[str, Any],
    *,
    body_html: str | None = None,
    fallback_item: dict[str, Any] | None = None,
) -> RawLegalRecord | None:
    """Convert a Federal Register document detail JSON (+ optional body HTML) to RawLegalRecord."""
    fallback = fallback_item or {}
    doc_number = str(
        detail.get("document_number") or fallback.get("document_number") or ""
    ).strip()
    if not doc_number:
        return None

    title = str(detail.get("title") or fallback.get("title") or "").strip()
    if not title:
        return None

    citation = str(detail.get("citation") or "").strip() or f"FR Doc. {doc_number}"
    effective_date = (
        _parse_iso_date(detail.get("effective_on"))
        or _parse_iso_date(detail.get("publication_date"))
        or _parse_iso_date(fallback.get("publication_date"))
    )

    abstract = str(detail.get("abstract") or fallback.get("abstract") or "").strip()
    body_text = extract_body_html_text(body_html) if body_html else ""
    content_text = body_text or abstract or title

    agencies_raw = detail.get("agencies") or fallback.get("agencies") or []
    agency_names = [
        str(a.get("name") or a.get("raw_name") or "").strip()
        for a in agencies_raw
        if isinstance(a, dict)
    ]
    agency_names = [name for name in agency_names if name]
    court_or_agency = ", ".join(agency_names) if agency_names else None

    source_url = (
        str(detail.get("html_url") or fallback.get("html_url") or "").strip()
        or f"https://www.federalregister.gov/d/{doc_number}"
    )

    return RawLegalRecord(
        jurisdiction="US-FED",
        doc_type=DocType.FEDERAL_LAW,
        doc_subtype="federal_register",
        raw_identifier=f"fr-{doc_number}",
        citation=citation,
        title=title,
        effective_or_decision_date=effective_date,
        date_precision=DatePrecision.DAY,
        source_name="federal_register",
        source_url=source_url,
        court_or_agency=court_or_agency,
        summary=abstract,
        content_text=content_text,
        raw_metadata={
            "document_number": doc_number,
            "type": detail.get("type") or fallback.get("type"),
            "publication_date": detail.get("publication_date")
            or fallback.get("publication_date"),
            "effective_on": detail.get("effective_on"),
            "pdf_url": detail.get("pdf_url") or fallback.get("pdf_url"),
            "body_html_url": detail.get("body_html_url"),
        },
    )


class FederalRegisterSource:
    """Adapter for Federal Register API v1 (multi-page list -> detail -> body_html_url)."""

    source_name: str = "federal_register"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def _fetch_document_detail(
        self,
        item: dict[str, Any],
        *,
        since_date: date | None,
        until_date: date | None,
        sem: asyncio.Semaphore,
    ) -> RawLegalRecord | None:
        doc_num = str(item.get("document_number") or "").strip()
        if not doc_num:
            return None
        async with sem:
            try:
                detail = await self._http.get_json(
                    f"{FEDERAL_REGISTER_API}/documents/{doc_num}.json"
                )
            except Exception as exc:
                logger.warning(
                    "Federal Register detail fetch failed for %s: %s", doc_num, exc
                )
                return None

            body_html: str | None = None
            body_html_url = detail.get("body_html_url")
            if isinstance(body_html_url, str) and body_html_url.startswith("http"):
                try:
                    resp = await self._http.get(body_html_url)
                    body_html = resp.text
                except Exception as exc:
                    logger.warning(
                        "Federal Register body_html fetch failed for %s: %s",
                        doc_num,
                        exc,
                    )

            record = parse_federal_register_detail(
                detail, body_html=body_html, fallback_item=item
            )
            if record is None:
                return None
            if (
                since_date is not None
                and record.effective_or_decision_date is not None
                and record.effective_or_decision_date < since_date
            ):
                return None
            if (
                until_date is not None
                and record.effective_or_decision_date is not None
                and record.effective_or_decision_date > until_date
            ):
                return None
            return record

    async def fetch(
        self,
        *,
        limit: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
        existing_ids: set[str] | None = None,
        batch_callback: Callable[[Sequence[RawLegalRecord]], Awaitable[None]] | None = None,
    ) -> list[RawLegalRecord]:
        per_page = min(max(limit * 2, 10), 100)
        page = 1
        max_pages = max(1, (limit // max(per_page, 1)) + 5)
        records: list[RawLegalRecord] = []
        seen_doc_nums: set[str] = set()
        sem = asyncio.Semaphore(4)

        while len(records) < limit and page <= max_pages:
            params: dict[str, Any] = {
                "per_page": per_page,
                "order": "newest",
            }
            if page > 1:
                params["page"] = page
            if since_date is not None:
                params["conditions[publication_date][gte]"] = since_date.isoformat()
            if until_date is not None:
                params["conditions[publication_date][lte]"] = until_date.isoformat()

            listing = await self._http.get_json(
                f"{FEDERAL_REGISTER_API}/documents.json",
                params=params,
            )
            results = listing.get("results") or []
            if not results:
                break

            page_items: list[dict[str, Any]] = []
            for item in results:
                if not isinstance(item, dict):
                    continue
                doc_num = str(item.get("document_number") or "").strip()
                if not doc_num or doc_num in seen_doc_nums:
                    continue
                if existing_ids and f"fr-{doc_num}" in existing_ids:
                    continue
                seen_doc_nums.add(doc_num)
                page_items.append(item)

            for chunk_start in range(0, len(page_items), 10):
                if len(records) >= limit:
                    break
                remaining = limit - len(records)
                sub = page_items[chunk_start : chunk_start + min(10, remaining + 2)]
                outcomes = await asyncio.gather(
                    *(
                        self._fetch_document_detail(
                            it,
                            since_date=since_date,
                            until_date=until_date,
                            sem=sem,
                        )
                        for it in sub
                    ),
                    return_exceptions=True,
                )
                valid_batch: list[RawLegalRecord] = []
                for out in outcomes:
                    if isinstance(out, RawLegalRecord):
                        if len(records) + len(valid_batch) < limit:
                            valid_batch.append(out)
                if valid_batch:
                    if batch_callback is not None:
                        await batch_callback(valid_batch)
                    records.extend(valid_batch)

            total_pages = listing.get("total_pages")
            next_page_url = listing.get("next_page_url")
            if not next_page_url and (
                not isinstance(total_pages, int) or page >= total_pages
            ):
                break
            page += 1

        return records[:limit]
