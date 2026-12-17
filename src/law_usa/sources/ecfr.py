from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from typing import Any

from lxml import etree

from law_usa.models import DatePrecision, DocType, RawLegalRecord
from law_usa.sources.http_client import ResilientHttpClient

logger = logging.getLogger(__name__)

ECFR_BASE_URL = "https://www.ecfr.gov/api/versioner/v1"
_SECTION_NUM_PREFIX_RE = re.compile(r"^\s*§+\s*")


def _parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def _collect_part_identifiers(node: dict[str, Any], out: list[str]) -> None:
    """Walk eCFR structure JSON tree and collect non-reserved part identifiers."""
    if node.get("reserved"):
        return
    if node.get("type") == "part":
        ident = str(node.get("identifier") or "").strip()
        if ident:
            out.append(ident)
        return
    for child in node.get("children") or []:
        if isinstance(child, dict):
            _collect_part_identifiers(child, out)


def parse_ecfr_xml(
    xml_bytes: bytes | str,
    *,
    title_number: int,
    title_name: str,
    part_number: str,
    effective_date: date | None,
    date_precision: DatePrecision = DatePrecision.DAY,
    source_url: str | None = None,
) -> list[RawLegalRecord]:
    """Parse eCFR full/part XML into per-section RawLegalRecord objects from DIV8 nodes."""
    raw_bytes = xml_bytes.encode("utf-8") if isinstance(xml_bytes, str) else xml_bytes
    if not raw_bytes.strip():
        return []

    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(raw_bytes, parser=parser)
    if root is None:
        return []

    records: list[RawLegalRecord] = []
    for div8 in root.xpath("descendant-or-self::DIV8"):
        sec_type = (div8.get("TYPE") or "").upper()
        if sec_type and sec_type != "SECTION":
            continue
        raw_n = (div8.get("N") or "").strip()
        head_el = div8.find("HEAD")
        head_text = (
            " ".join("".join(head_el.itertext()).split()) if head_el is not None else ""
        )

        section_num = _SECTION_NUM_PREFIX_RE.sub("", raw_n).strip()
        if not section_num and head_text:
            m = re.search(r"§+\s*([0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)", head_text)
            if m:
                section_num = m.group(1)
        if not section_num:
            continue

        body_parts: list[str] = []
        for child in div8:
            if child.tag == "HEAD":
                continue
            txt = " ".join("".join(child.itertext()).split())
            if txt:
                body_parts.append(txt)

        if not body_parts:
            full_txt = " ".join("".join(div8.itertext()).split())
            if head_text and full_txt.startswith(head_text):
                full_txt = full_txt[len(head_text) :].strip()
            if full_txt:
                body_parts.append(full_txt)

        content_text = "\n\n".join(body_parts).strip()
        if not content_text:
            continue

        citation = f"{title_number} C.F.R. § {section_num}"
        title = head_text or f"{citation} ({title_name})"
        sec_url = (
            source_url
            or f"https://www.ecfr.gov/current/title-{title_number}/part-{part_number}/section-{section_num}"
        )

        records.append(
            RawLegalRecord(
                jurisdiction="US-FED",
                doc_type=DocType.FEDERAL_LAW,
                doc_subtype="cfr",
                raw_identifier=f"cfr-title-{title_number}-sec-{section_num}",
                citation=citation,
                title=title,
                effective_or_decision_date=effective_date,
                date_precision=date_precision,
                source_name="ecfr",
                source_url=sec_url,
                court_or_agency=f"Code of Federal Regulations Title {title_number} - {title_name}",
                content_text=content_text,
                raw_metadata={
                    "title_number": title_number,
                    "title_name": title_name,
                    "part_number": part_number,
                    "section_number": section_num,
                },
            )
        )
    return records


class ECFRSource:
    """Adapter for eCFR Versioner API (titles -> structure -> full XML DIV8 sections)."""

    source_name: str = "ecfr"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._http = http_client

    async def fetch(
        self,
        *,
        limit: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
        batch_callback: Callable[[Sequence[RawLegalRecord]], Awaitable[None]] | None = None,
    ) -> list[RawLegalRecord]:
        titles_payload = await self._http.get_json(f"{ECFR_BASE_URL}/titles.json")
        titles = titles_payload.get("titles") or []

        candidates: list[dict[str, Any]] = []
        for item in titles:
            if not isinstance(item, dict) or item.get("reserved"):
                continue
            issue_date_str = item.get("up_to_date_as_of") or item.get("latest_issue_date")
            if not issue_date_str:
                continue
            amended = _parse_iso_date(item.get("latest_amended_on"))
            up_to_date = _parse_iso_date(issue_date_str)
            eff_date = amended or up_to_date
            if since_date is not None and eff_date is not None and eff_date < since_date:
                continue
            if until_date is not None and eff_date is not None and eff_date > until_date:
                continue
            candidates.append(item)

        if since_date is not None and not candidates:
            for item in titles:
                if isinstance(item, dict) and not item.get("reserved"):
                    up_to_date = _parse_iso_date(
                        item.get("up_to_date_as_of") or item.get("latest_issue_date")
                    )
                    if up_to_date and up_to_date >= since_date:
                        candidates.append(item)

        # Distribute quota across multiple CFR titles during deep collection
        max_sections_per_title: int | None = (
            max(25, limit // min(len(candidates), 15))
            if limit >= 50 and len(candidates) > 1
            else None
        )
        max_parts_per_title = 3 if limit <= 15 else max(6, limit // 15)

        collected: list[RawLegalRecord] = []
        for title_meta in candidates:
            if len(collected) >= limit:
                break
            title_num = int(title_meta["number"])
            title_name = str(title_meta.get("name") or f"Title {title_num}")
            version_date = str(
                title_meta.get("up_to_date_as_of") or title_meta.get("latest_issue_date")
            )
            eff_date = _parse_iso_date(title_meta.get("latest_amended_on")) or _parse_iso_date(
                version_date
            )

            struct_url = (
                f"{ECFR_BASE_URL}/structure/{version_date}/title-{title_num}.json"
            )
            try:
                struct_json = await self._http.get_json(struct_url)
            except Exception as exc:
                logger.warning("eCFR structure fetch failed for title %s: %s", title_num, exc)
                continue

            parts: list[str] = []
            _collect_part_identifiers(struct_json, parts)
            if not parts:
                continue

            title_count = 0
            for part_id in parts[:max_parts_per_title]:
                if len(collected) >= limit:
                    break
                if max_sections_per_title is not None and title_count >= max_sections_per_title:
                    break
                xml_url = f"{ECFR_BASE_URL}/full/{version_date}/title-{title_num}.xml"
                try:
                    resp = await self._http.get(
                        xml_url,
                        params={"part": part_id},
                        headers={"Accept-Encoding": "gzip"},
                    )
                except Exception as exc:
                    logger.warning(
                        "eCFR part XML fetch failed for title %s part %s: %s",
                        title_num,
                        part_id,
                        exc,
                    )
                    continue
                parsed = parse_ecfr_xml(
                    resp.content,
                    title_number=title_num,
                    title_name=title_name,
                    part_number=part_id,
                    effective_date=eff_date,
                    date_precision=DatePrecision.DAY,
                )
                remaining_total = limit - len(collected)
                remaining_title = (
                    max_sections_per_title - title_count
                    if max_sections_per_title is not None
                    else remaining_total
                )
                take = min(len(parsed), remaining_total, remaining_title)
                if take > 0:
                    slice_recs = parsed[:take]
                    if batch_callback is not None:
                        await batch_callback(slice_recs)
                    collected.extend(slice_recs)
                    title_count += take

        return collected[:limit]
