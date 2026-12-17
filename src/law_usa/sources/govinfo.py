from __future__ import annotations

import asyncio
import email.utils
import io
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import date, datetime
from typing import Any

from bs4 import BeautifulSoup
from lxml import etree
from pypdf import PdfReader

from law_usa.models import DatePrecision, DocType, RawLegalRecord
from law_usa.sources.http_client import HttpSizeLimitError, ResilientHttpClient

logger = logging.getLogger(__name__)

GOVINFO_BASE = "https://www.govinfo.gov"
MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB cap
MAX_PDF_PAGES = 40

_USCODE_TITLE_RE = re.compile(r"USCODE-(\d{4})-title(\d+)", re.IGNORECASE)
_USCODE_SPLIT_RE = re.compile(
    r"(?=<h[34][^>]*>\s*(?:&sect;|&#167;|§)\s*[0-9A-Za-z])",
    re.IGNORECASE,
)
_USCODE_HEAD_SEC_RE = re.compile(
    r"^\s*§+\s*([0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)\.?\s*(.*)$"
)
_PLAW_PKG_RE = re.compile(r"(PLAW-\d+publ\d+)", re.IGNORECASE)
_PLAW_CIT_RE = re.compile(r"PLAW-(\d+)publ(\d+)", re.IGNORECASE)
_SITEMAP_YEAR_RE = re.compile(r"_(\d{4})_")

# High-value federal U.S. Code titles prioritized during broad multi-title backfills
_PRIORITY_USCODE_TITLES: tuple[int, ...] = (
    1, 5, 11, 15, 17, 18, 26, 28, 29, 42, 47, 8, 12, 20, 21, 31, 35, 49,
)


def _parse_date_flexible(value: str | None) -> tuple[date | None, DatePrecision]:
    if not value or not value.strip():
        return None, DatePrecision.ESTIMATED
    cleaned = value.strip()
    if re.fullmatch(r"\d{4}", cleaned):
        return date(int(cleaned), 1, 1), DatePrecision.YEAR
    if re.fullmatch(r"\d{4}-\d{2}", cleaned):
        year, month = int(cleaned[:4]), int(cleaned[5:7])
        return date(year, month, 1), DatePrecision.MONTH
    try:
        return date.fromisoformat(cleaned[:10]), DatePrecision.DAY
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(cleaned)
        return dt.date(), DatePrecision.DAY
    except (TypeError, ValueError):
        return None, DatePrecision.ESTIMATED


def parse_sitemap_index(xml_bytes: bytes | str) -> list[tuple[str, str]]:
    """Parse sitemapindex XML into (loc, lastmod) tuples."""
    raw = xml_bytes.encode("utf-8") if isinstance(xml_bytes, str) else xml_bytes
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(raw, parser=parser)
    if root is None:
        return []
    entries: list[tuple[str, str]] = []
    for node in root.xpath(".//*[local-name()='sitemap']"):
        loc = (node.findtext("{*}loc") or "").strip()
        lastmod = (node.findtext("{*}lastmod") or "").strip()
        if loc:
            entries.append((loc, lastmod))
    return entries


def parse_urlset_sorted_desc(xml_bytes: bytes | str) -> list[tuple[str, str]]:
    """Parse urlset XML and sort <url> entries by <lastmod> descending."""
    raw = xml_bytes.encode("utf-8") if isinstance(xml_bytes, str) else xml_bytes
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(raw, parser=parser)
    if root is None:
        return []
    entries: list[tuple[str, str]] = []
    for node in root.xpath(".//*[local-name()='url']"):
        loc = (node.findtext("{*}loc") or "").strip()
        lastmod = (node.findtext("{*}lastmod") or "").strip()
        if loc:
            entries.append((loc, lastmod))
    entries.sort(key=lambda item: item[1], reverse=True)
    return entries


def split_uscode_html(
    html: str,
    *,
    pkg_id: str,
    title_num: int,
    effective_date: date | None,
    date_precision: DatePrecision = DatePrecision.YEAR,
    max_sections: int | None = None,
) -> list[RawLegalRecord]:
    """Split a GovInfo USCODE Title HTML document into per-section RawLegalRecord objects."""
    if not html.strip():
        return []

    chunks = _USCODE_SPLIT_RE.split(html)
    records: list[RawLegalRecord] = []

    for chunk in chunks:
        if max_sections is not None and len(records) >= max_sections:
            break
        if "<h3" not in chunk.lower() and "<h4" not in chunk.lower():
            continue

        soup = BeautifulSoup(chunk, "lxml")
        head = soup.find(["h3", "h4"])
        if head is None:
            continue
        head_text = " ".join(head.get_text(" ", strip=True).split())
        m = _USCODE_HEAD_SEC_RE.match(head_text)
        if not m:
            continue

        section_num = m.group(1).strip()
        section_heading = m.group(2).strip() or head_text

        paragraphs: list[str] = []
        for el in soup.find_all(["p", "div"], recursive=True):
            cls = " ".join(el.get("class") or [])
            if el.name == "div" and not cls:
                continue
            if el.name == "p" or "statutory-body" in cls or "note-body" in cls:
                txt = " ".join(el.get_text(" ", strip=True).split())
                if txt and txt not in paragraphs:
                    paragraphs.append(txt)

        if not paragraphs:
            full_text = " ".join(soup.get_text(" ", strip=True).split())
            if full_text.startswith(head_text):
                full_text = full_text[len(head_text) :].strip()
            if full_text:
                paragraphs.append(full_text)

        content_text = "\n\n".join(paragraphs).strip()
        if not content_text:
            continue

        citation = f"{title_num} U.S.C. § {section_num}"
        records.append(
            RawLegalRecord(
                jurisdiction="US-FED",
                doc_type=DocType.FEDERAL_LAW,
                doc_subtype="us_code",
                raw_identifier=f"uscode-{title_num}-sec-{section_num}",
                citation=citation,
                title=f"{citation} - {section_heading}",
                effective_or_decision_date=effective_date,
                date_precision=date_precision,
                source_name="govinfo_uscode",
                source_url=f"{GOVINFO_BASE}/app/details/{pkg_id}",
                court_or_agency=f"United States Code Title {title_num}",
                content_text=content_text,
                raw_metadata={
                    "package_id": pkg_id,
                    "title_number": title_num,
                    "section_number": section_num,
                },
            )
        )
    return records


def extract_pdf_text_sync(
    pdf_bytes: bytes, *, max_pages: int = MAX_PDF_PAGES
) -> str:
    """Extract text from PDF bytes up to max_pages, stripping NUL bytes."""
    if not pdf_bytes:
        return ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        logger.debug("pypdf failed to open PDF: %s", exc)
        return ""
    pages_text: list[str] = []
    for idx, page in enumerate(reader.pages):
        if idx >= max_pages:
            break
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        cleaned = txt.replace("\x00", "").strip()
        if cleaned:
            pages_text.append(cleaned)
    return "\n\n".join(pages_text).strip()


def parse_uscourts_mods(
    mods_bytes: bytes | str, *, package_id: str
) -> dict[str, Any]:
    """Parse package-level metadata and <relatedItem type='constituent'> granules from USCOURTS mods.xml."""
    raw = mods_bytes.encode("utf-8") if isinstance(mods_bytes, str) else mods_bytes
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(raw, parser=parser)
    if root is None:
        return {}

    pkg_title = " ".join((root.findtext(".//{*}titleInfo/{*}title") or "").split())
    case_number = " ".join((root.findtext(".//{*}extension/{*}caseNumber") or "").split())
    court_name = " ".join((root.findtext(".//{*}extension/{*}courtName") or "").split())
    pkg_date_str = (root.findtext(".//{*}originInfo/{*}dateIssued") or "").strip()

    parties: list[str] = []
    for p_el in root.xpath(".//*[local-name()='party']"):
        full = " ".join("".join(p_el.itertext()).split())
        if full and full not in parties:
            parties.append(full)
    if not parties:
        for name_el in root.xpath(
            ".//*[local-name()='name'][@type='personal']/*[local-name()='namePart']"
        ):
            txt = " ".join("".join(name_el.itertext()).split())
            if txt and txt not in parties:
                parties.append(txt)

    constituents: list[dict[str, Any]] = []
    for ri in root.xpath(".//*[local-name()='relatedItem'][@type='constituent']"):
        access_id = (ri.findtext(".//{*}accessId") or "").strip()
        if not access_id:
            access_id = (ri.findtext(".//{*}identifier[@type='accessId']") or "").strip()
        if not access_id:
            ri_id = (ri.get("ID") or "").strip()
            access_id = ri_id[3:] if ri_id.startswith("id-") else ri_id
        date_issued = (ri.findtext(".//{*}dateIssued") or pkg_date_str).strip()
        docket_text = " ".join((ri.findtext(".//{*}docketText") or "").split())
        sub_title = " ".join((ri.findtext(".//{*}titleInfo/{*}title") or "").split())

        pdf_url: str | None = None
        detail_url: str | None = None
        for loc in ri.xpath(".//*[local-name()='location']/*[local-name()='url']"):
            url_txt = (loc.text or "").strip()
            if not url_txt:
                continue
            label = (loc.get("displayLabel") or "").lower()
            access = (loc.get("access") or "").lower()
            if "pdf" in label or url_txt.lower().endswith(".pdf"):
                pdf_url = url_txt
            elif "object in context" in access or "content detail" in label:
                detail_url = url_txt

        if not pdf_url and access_id:
            pdf_url = f"{GOVINFO_BASE}/content/pkg/{package_id}/pdf/{access_id}.pdf"
        if not detail_url and access_id:
            detail_url = f"{GOVINFO_BASE}/app/details/{package_id}/{access_id}"

        constituents.append(
            {
                "access_id": access_id,
                "title": sub_title,
                "date_issued": date_issued,
                "docket_text": docket_text,
                "pdf_url": pdf_url,
                "detail_url": detail_url,
            }
        )

    return {
        "package_id": package_id,
        "title": pkg_title,
        "case_number": case_number,
        "court_name": court_name,
        "date_issued": pkg_date_str,
        "parties": parties,
        "constituents": constituents,
    }


def parse_plaw_rss(rss_bytes: bytes | str) -> list[dict[str, str]]:
    """Parse GovInfo rss/plaw.xml feed items."""
    raw = rss_bytes.encode("utf-8") if isinstance(rss_bytes, str) else rss_bytes
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(raw, parser=parser)
    if root is None:
        return []
    items: list[dict[str, str]] = []
    for item in root.xpath(".//item"):
        title = " ".join((item.findtext("title") or "").split())
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        desc = " ".join((item.findtext("description") or "").split())
        m = _PLAW_PKG_RE.search(link)
        pkg_id = m.group(1) if m else ""
        if pkg_id:
            items.append(
                {
                    "package_id": pkg_id,
                    "title": title,
                    "link": link,
                    "pub_date": pub_date,
                    "description": desc,
                }
            )
    return items


def _extract_sitemap_year(url: str) -> int | None:
    m = _SITEMAP_YEAR_RE.search(url)
    return int(m.group(1)) if m else None


class GovInfoStatuteSource:
    """Adapter for GovInfo USCODE section splitting and Public Laws (PLAW)."""

    source_name: str = "govinfo"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def fetch_uscode(
        self,
        *,
        limit: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
        batch_callback: Callable[[Sequence[RawLegalRecord]], Awaitable[None]] | None = None,
    ) -> list[RawLegalRecord]:
        idx_resp = await self._http.get(
            f"{GOVINFO_BASE}/sitemap/USCODE_sitemap_index.xml"
        )
        sitemaps = parse_sitemap_index(idx_resp.content)
        if not sitemaps:
            return []
        sitemaps.sort(key=lambda item: item[0], reverse=True)
        latest_sitemap_url = sitemaps[0][0]

        sm_resp = await self._http.get(latest_sitemap_url)
        entries = parse_urlset_sorted_desc(sm_resp.content)

        parsed_pkgs: list[tuple[int, str, str]] = []
        seen_titles: set[int] = set()
        for loc, lastmod in entries:
            m = _USCODE_TITLE_RE.search(loc)
            if not m:
                continue
            year_str, title_num_str = m.group(1), m.group(2)
            t_num = int(title_num_str)
            if t_num in seen_titles:
                continue
            seen_titles.add(t_num)
            pkg_id = f"USCODE-{year_str}-title{title_num_str}"
            parsed_pkgs.append((t_num, pkg_id, lastmod))

        # For deep multi-title collection (limit >= 50), prioritize diverse high-value federal titles
        if limit >= 50:
            priority_rank = {t: idx for idx, t in enumerate(_PRIORITY_USCODE_TITLES)}
            parsed_pkgs.sort(key=lambda x: (priority_rank.get(x[0], 1000 + x[0]), x[0]))
            per_title_cap: int | None = max(30, limit // min(len(parsed_pkgs), 18))
        else:
            parsed_pkgs.sort(key=lambda x: x[0])
            per_title_cap = None

        records: list[RawLegalRecord] = []
        for title_num, pkg_id, lastmod in parsed_pkgs:
            if len(records) >= limit:
                break
            eff_date, prec = _parse_date_flexible(lastmod[:10] if lastmod else None)
            if eff_date is None:
                year_m = _USCODE_TITLE_RE.search(pkg_id)
                if year_m:
                    eff_date = date(int(year_m.group(1)), 1, 1)
                    prec = DatePrecision.YEAR
            if since_date is not None and eff_date is not None and eff_date < since_date:
                continue
            if until_date is not None and eff_date is not None and eff_date > until_date:
                continue

            htm_url = f"{GOVINFO_BASE}/content/pkg/{pkg_id}/html/{pkg_id}.htm"
            try:
                htm_resp = await self._http.get(
                    htm_url,
                    headers={"Accept-Encoding": "gzip"},
                    max_bytes=40 * 1024 * 1024,
                )
            except Exception as exc:
                logger.warning("USCODE HTML fetch failed for %s: %s", pkg_id, exc)
                continue

            remaining = limit - len(records)
            max_for_title = min(remaining, per_title_cap) if per_title_cap else remaining
            sections = await asyncio.to_thread(
                split_uscode_html,
                htm_resp.text,
                pkg_id=pkg_id,
                title_num=title_num,
                effective_date=eff_date,
                date_precision=prec,
                max_sections=max_for_title,
            )
            if sections and batch_callback is not None:
                await batch_callback(sections)
            records.extend(sections)

        return records[:limit]

    async def fetch_public_laws(
        self,
        *,
        limit: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
        existing_ids: set[str] | None = None,
        batch_callback: Callable[[Sequence[RawLegalRecord]], Awaitable[None]] | None = None,
    ) -> list[RawLegalRecord]:
        items: list[dict[str, str]] = []
        seen_pkgs: set[str] = set()
        try:
            rss_resp = await self._http.get(f"{GOVINFO_BASE}/rss/plaw.xml")
            for it in parse_plaw_rss(rss_resp.content):
                pkg_id = it["package_id"]
                if pkg_id not in seen_pkgs:
                    seen_pkgs.add(pkg_id)
                    items.append(it)
        except Exception as exc:
            logger.warning("PLAW RSS fetch failed, trying sitemap: %s", exc)

        # Expand into historical PLAW sitemaps whenever RSS has fewer items than requested
        if len(items) < limit:
            try:
                idx_resp = await self._http.get(
                    f"{GOVINFO_BASE}/sitemap/PLAW_sitemap_index.xml"
                )
                sitemaps = parse_sitemap_index(idx_resp.content)
                sitemaps.sort(key=lambda s: s[0], reverse=True)
                target_needed = max(limit * 2, limit + 20)
                for sm_url, _ in sitemaps:
                    if len(items) >= target_needed:
                        break
                    sm_year = _extract_sitemap_year(sm_url)
                    if since_date is not None and sm_year is not None and sm_year < since_date.year:
                        continue
                    if until_date is not None and sm_year is not None and sm_year > until_date.year:
                        continue
                    try:
                        sm_resp = await self._http.get(sm_url)
                    except Exception as exc:
                        logger.warning("PLAW sitemap %s failed: %s", sm_url, exc)
                        continue
                    for loc, lastmod in parse_urlset_sorted_desc(sm_resp.content):
                        if len(items) >= target_needed:
                            break
                        m = _PLAW_PKG_RE.search(loc)
                        if m and m.group(1) not in seen_pkgs:
                            seen_pkgs.add(m.group(1))
                            items.append(
                                {
                                    "package_id": m.group(1),
                                    "title": m.group(1),
                                    "link": loc,
                                    "pub_date": lastmod,
                                    "description": "",
                                }
                            )
            except Exception as exc:
                logger.warning("PLAW sitemap expansion failed: %s", exc)

        records: list[RawLegalRecord] = []
        pending_batch: list[RawLegalRecord] = []

        for item in items:
            if len(records) >= limit:
                break
            pkg_id = item["package_id"]
            if existing_ids and pkg_id.lower() in existing_ids:
                continue

            cit_m = _PLAW_CIT_RE.search(pkg_id)
            citation = (
                f"Pub. L. {cit_m.group(1)}-{cit_m.group(2)}" if cit_m else pkg_id
            )
            title = item.get("title") or citation
            eff_date, prec = _parse_date_flexible(item.get("pub_date"))

            try:
                mods_resp = await self._http.get(
                    f"{GOVINFO_BASE}/metadata/pkg/{pkg_id}/mods.xml"
                )
                parser = etree.XMLParser(
                    recover=True, resolve_entities=False, no_network=True
                )
                mroot = etree.fromstring(mods_resp.content, parser=parser)
                if mroot is not None:
                    mods_title = " ".join(
                        (mroot.findtext(".//{*}titleInfo/{*}title") or "").split()
                    )
                    if mods_title:
                        title = mods_title
                    mods_date = (
                        mroot.findtext(".//{*}originInfo/{*}dateIssued") or ""
                    ).strip()
                    parsed_d, parsed_p = _parse_date_flexible(mods_date)
                    if parsed_d is not None:
                        eff_date, prec = parsed_d, parsed_p
            except Exception as exc:
                logger.debug("PLAW mods fetch skipped for %s: %s", pkg_id, exc)

            if since_date is not None and eff_date is not None and eff_date < since_date:
                continue
            if until_date is not None and eff_date is not None and eff_date > until_date:
                continue

            content_text = ""
            try:
                htm_resp = await self._http.get(
                    f"{GOVINFO_BASE}/content/pkg/{pkg_id}/html/{pkg_id}.htm",
                    headers={"Accept-Encoding": "gzip"},
                )
                soup = BeautifulSoup(htm_resp.text, "lxml")
                content_text = " ".join(soup.get_text(" ", strip=True).split())
            except Exception:
                content_text = ""

            if not content_text:
                content_text = item.get("description") or title

            rec = RawLegalRecord(
                jurisdiction="US-FED",
                doc_type=DocType.FEDERAL_LAW,
                doc_subtype="public_law",
                raw_identifier=pkg_id.lower(),
                citation=citation,
                title=title,
                effective_or_decision_date=eff_date,
                date_precision=prec,
                source_name="govinfo_plaw",
                source_url=item.get("link") or f"{GOVINFO_BASE}/app/details/{pkg_id}",
                court_or_agency="United States Congress",
                summary=item.get("description") or "",
                content_text=content_text,
                raw_metadata={"package_id": pkg_id},
            )
            records.append(rec)
            pending_batch.append(rec)
            if batch_callback is not None and len(pending_batch) >= 25:
                await batch_callback(pending_batch)
                pending_batch = []

        if pending_batch and batch_callback is not None:
            await batch_callback(pending_batch)

        return records[:limit]

    async def fetch(
        self,
        *,
        limit: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
    ) -> list[RawLegalRecord]:
        uscode = await self.fetch_uscode(
            limit=limit, since_date=since_date, until_date=until_date
        )
        plaw = await self.fetch_public_laws(
            limit=limit, since_date=since_date, until_date=until_date
        )
        return uscode + plaw


class GovInfoUSCourtsSource:
    """Adapter for federal court cases via GovInfo USCOURTS sitemaps + MODS + PDF."""

    source_name: str = "govinfo_uscourts"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def _fetch_single_package(
        self,
        *,
        loc: str,
        lastmod: str,
        pkg_id: str,
        since_date: date | None,
        until_date: date | None,
        existing_ids: set[str] | None,
        sem: asyncio.Semaphore,
    ) -> RawLegalRecord | None:
        async with sem:
            try:
                mods_resp = await self._http.get(
                    f"{GOVINFO_BASE}/metadata/pkg/{pkg_id}/mods.xml"
                )
                meta = parse_uscourts_mods(mods_resp.content, package_id=pkg_id)
            except Exception as exc:
                logger.warning("USCOURTS MODS fetch failed for %s: %s", pkg_id, exc)
                return None

            constituents = meta.get("constituents") or []
            granule = constituents[-1] if constituents else {}
            access_id = granule.get("access_id") or pkg_id
            if existing_ids and access_id.lower() in existing_ids:
                return None

            date_str = (
                granule.get("date_issued")
                or meta.get("date_issued")
                or (lastmod[:10] if lastmod else "")
            )
            eff_date, prec = _parse_date_flexible(date_str)
            if since_date is not None and eff_date is not None and eff_date < since_date:
                return None
            if until_date is not None and eff_date is not None and eff_date > until_date:
                return None

            docket_text = granule.get("docket_text") or ""
            case_number = meta.get("case_number") or ""
            court_name = meta.get("court_name") or "United States Federal Court"
            pkg_title = meta.get("title") or granule.get("title") or access_id
            citation = case_number or access_id

            pdf_text = ""
            pdf_url = granule.get("pdf_url")
            if pdf_url:
                try:
                    pdf_bytes = await self._http.get_bytes(
                        pdf_url, max_bytes=MAX_PDF_BYTES
                    )
                    pdf_text = await asyncio.to_thread(
                        extract_pdf_text_sync, pdf_bytes, max_pages=MAX_PDF_PAGES
                    )
                except HttpSizeLimitError as exc:
                    logger.info("Skipping oversized USCOURTS PDF %s: %s", pdf_url, exc)
                except Exception as exc:
                    logger.debug(
                        "USCOURTS PDF fetch/parse failed for %s: %s", pdf_url, exc
                    )

            fallback_summary = (
                f"{pkg_title} ({court_name}, Docket {case_number}). {docket_text}".strip()
            )
            content_text = pdf_text or docket_text or fallback_summary

            return RawLegalRecord(
                jurisdiction="US-FED",
                doc_type=DocType.CASE,
                doc_subtype="federal_court_opinion",
                raw_identifier=access_id.lower(),
                citation=citation,
                docket_number=case_number or None,
                title=pkg_title,
                effective_or_decision_date=eff_date,
                date_precision=prec,
                source_name="govinfo_uscourts",
                source_url=granule.get("detail_url") or loc,
                court_or_agency=court_name,
                parties=meta.get("parties") or [],
                summary=docket_text or fallback_summary[:500],
                content_text=content_text,
                raw_metadata={
                    "package_id": pkg_id,
                    "access_id": access_id,
                    "pdf_url": pdf_url,
                    "lastmod": lastmod,
                    "docket_text": docket_text,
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
        idx_resp = await self._http.get(
            f"{GOVINFO_BASE}/sitemap/USCOURTS_sitemap_index.xml"
        )
        sitemaps = parse_sitemap_index(idx_resp.content)
        if not sitemaps:
            return []

        current_year = datetime.now().year
        min_year = since_date.year if since_date is not None else (
            current_year - 1 if limit <= 20 else 2020
        )
        max_year = until_date.year if until_date is not None else current_year + 1

        filtered_sitemaps: list[tuple[str, str, int]] = []
        for sm_url, lastmod in sitemaps:
            yr = _extract_sitemap_year(sm_url)
            if yr is not None and (yr < min_year or yr > max_year):
                continue
            filtered_sitemaps.append((sm_url, lastmod, yr or 0))

        if not filtered_sitemaps:
            filtered_sitemaps = [
                (sm_url, lastmod, _extract_sitemap_year(sm_url) or 0)
                for sm_url, lastmod in sitemaps
            ]

        # Newest year and most recently modified sitemaps first
        filtered_sitemaps.sort(key=lambda s: (s[2], s[1], s[0]), reverse=True)

        records: list[RawLegalRecord] = []
        max_sitemaps_to_scan = max(6, min(len(filtered_sitemaps), limit))
        sem = asyncio.Semaphore(4)

        for sm_url, _, _ in filtered_sitemaps[:max_sitemaps_to_scan]:
            if len(records) >= limit:
                break
            try:
                sm_resp = await self._http.get(sm_url)
            except Exception as exc:
                logger.warning("USCOURTS sitemap fetch failed for %s: %s", sm_url, exc)
                continue

            sorted_urls = parse_urlset_sorted_desc(sm_resp.content)
            remaining = limit - len(records)
            per_sitemap_cap = min(
                len(sorted_urls),
                max(remaining * 2, 10) if limit <= 20 else max(min(remaining, 40), 15),
            )

            candidates: list[tuple[str, str, str]] = []
            for loc, lastmod in sorted_urls[:per_sitemap_cap]:
                pkg_id = loc.rstrip("/").split("/")[-1]
                if not pkg_id.startswith("USCOURTS-"):
                    continue
                if existing_ids and f"{pkg_id.lower()}-0" in existing_ids:
                    continue
                candidates.append((loc, lastmod, pkg_id))

            # Process in bounded chunks so we stop cleanly at `limit`
            for chunk_start in range(0, len(candidates), 8):
                if len(records) >= limit:
                    break
                sub = candidates[chunk_start : chunk_start + 8]
                outcomes = await asyncio.gather(
                    *(
                        self._fetch_single_package(
                            loc=loc,
                            lastmod=lastmod,
                            pkg_id=pkg_id,
                            since_date=since_date,
                            until_date=until_date,
                            existing_ids=existing_ids,
                            sem=sem,
                        )
                        for loc, lastmod, pkg_id in sub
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

        return records[:limit]
