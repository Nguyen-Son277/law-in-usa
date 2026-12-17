from __future__ import annotations

import asyncio
import io
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pyarrow.parquet as pq
from pydantic import HttpUrl, TypeAdapter, ValidationError

from law_usa.agents.normalizer import parse_http_or_iso_date
from law_usa.agents.state_registry import StateRegistryEntry
from law_usa.models import DatePrecision, DocType, RawLegalRecord
from law_usa.sources.http_client import ResilientHttpClient

logger = logging.getLogger(__name__)

OPEN_US_LAW_INDEX_URL = "https://oss-data-us.vaquill.ai/index.json"
MAX_PARQUET_BYTES = 180 * 1024 * 1024  # 180 MB cap for large state statute archives
MIN_TEXT_CHARS = 40

_SKIP_ACT_STATUSES: frozenset[str] = frozenset(
    {"repealed", "reserved", "superseded"}
)
_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)

_DESIRED_PARQUET_COLUMNS: tuple[str, ...] = (
    "act_id",
    "citation",
    "citation_short",
    "state",
    "jurisdiction",
    "document_type",
    "title_number",
    "title_name",
    "chapter",
    "chapter_name",
    "section_number",
    "section_title",
    "breadcrumb",
    "display_path",
    "act_status",
    "text",
    "word_count",
    "source_url",
    "last_amended_year",
    "subsection_count",
    "year",
)


def _valid_http_url(candidate: Any, fallback: str) -> str:
    if isinstance(candidate, str):
        cleaned = candidate.strip()
        if cleaned.startswith(("http://", "https://")):
            parsed = urlparse(cleaned)
            if parsed.netloc:
                try:
                    _HTTP_URL_ADAPTER.validate_python(cleaned)
                    return cleaned
                except ValidationError:
                    pass
    return fallback


def _resolve_year_date(
    last_amended_year: Any,
    year: Any,
    last_modified_header: str | None,
) -> tuple[date | None, DatePrecision]:
    for raw_yr in (last_amended_year, year):
        if raw_yr is not None and not isinstance(raw_yr, bool):
            try:
                yr = int(raw_yr)
            except (TypeError, ValueError):
                yr = 0
            if 1789 <= yr <= 2030:
                return date(yr, 1, 1), DatePrecision.YEAR

    parsed_lm = parse_http_or_iso_date(last_modified_header)
    if parsed_lm is not None:
        return parsed_lm, DatePrecision.ESTIMATED
    return None, DatePrecision.ESTIMATED


def _resolve_doc_subtype(filename: str, document_type: Any) -> str:
    lower_name = filename.lower()
    doc_type_str = str(document_type or "").strip().lower()
    if "_statutes" in lower_name or doc_type_str == "statute":
        return "state_statute"
    if "_constitutions" in lower_name or doc_type_str == "constitution":
        return "state_constitution"
    if "_regulations" in lower_name or doc_type_str == "regulation":
        return "state_regulation"
    return "state_statute"


def _extract_records_from_parquet_file(
    pf: pq.ParquetFile,
    *,
    state: StateRegistryEntry,
    filename: str,
    parquet_url: str,
    limit: int = 5,
    since_date: date | None = None,
    until_date: date | None = None,
    last_modified_header: str | None = None,
    start_row_offset: int = 0,
) -> list[RawLegalRecord]:
    available_cols = set(pf.schema_arrow.names)
    selected_cols = [c for c in _DESIRED_PARQUET_COLUMNS if c in available_cols]
    if not selected_cols or pf.num_row_groups == 0:
        return []

    records: list[RawLegalRecord] = []
    seen_ids: set[str] = set()
    chunk_size = min(max(50, limit * 4), 2000)
    matched_seen = 0

    for rg_idx in range(pf.num_row_groups):
        if len(records) >= limit:
            break
        rg_table = pf.read_row_group(rg_idx, columns=selected_cols)
        if rg_table.num_rows == 0:
            continue
        for offset in range(0, rg_table.num_rows, chunk_size):
            if len(records) >= limit:
                break
            batch = rg_table.slice(offset, min(chunk_size, rg_table.num_rows - offset))
            for row in batch.to_pylist():
                if len(records) >= limit:
                    break

                act_status = str(row.get("act_status") or "").strip().lower()
                if act_status in _SKIP_ACT_STATUSES:
                    continue

                raw_text = row.get("text")
                if not isinstance(raw_text, str):
                    continue
                text_cleaned = raw_text.strip()
                if len(text_cleaned) < MIN_TEXT_CHARS:
                    continue

                citation = (
                    str(row.get("citation") or "").strip()
                    or str(row.get("citation_short") or "").strip()
                    or str(row.get("section_title") or "").strip()
                )
                if not citation:
                    continue

                title = (
                    str(row.get("section_title") or "").strip()
                    or str(row.get("display_path") or "").strip()
                    or citation
                )
                raw_identifier = (
                    str(row.get("act_id") or "").strip()
                    or f"{state.code.lower()}-{citation}"
                )
                if raw_identifier in seen_ids:
                    continue

                eff_date, date_precision = _resolve_year_date(
                    row.get("last_amended_year"),
                    row.get("year"),
                    last_modified_header,
                )
                if since_date is not None and eff_date is not None and eff_date < since_date:
                    continue
                if until_date is not None and eff_date is not None and eff_date > until_date:
                    continue

                seen_ids.add(raw_identifier)
                if matched_seen < start_row_offset:
                    matched_seen += 1
                    continue
                matched_seen += 1

                doc_subtype = _resolve_doc_subtype(filename, row.get("document_type"))
                source_url = _valid_http_url(row.get("source_url"), parquet_url)
                title_name = str(row.get("title_name") or "").strip() or None

                records.append(
                    RawLegalRecord(
                        jurisdiction=state.jurisdiction,
                        doc_type=DocType.STATE_LAW,
                        doc_subtype=doc_subtype,
                        raw_identifier=raw_identifier,
                        citation=citation,
                        title=title,
                        effective_or_decision_date=eff_date,
                        date_precision=date_precision,
                        source_name="open_us_law",
                        source_url=source_url,
                        court_or_agency=title_name,
                        content_text=text_cleaned,
                        raw_metadata={
                            "state_code": state.code,
                            "parquet_file": filename,
                            "parquet_url": parquet_url,
                            "act_status": act_status or None,
                            "chapter": row.get("chapter"),
                            "chapter_name": row.get("chapter_name"),
                            "display_path": row.get("display_path"),
                            "last_amended_year": row.get("last_amended_year"),
                            "year": row.get("year"),
                            "last_modified": last_modified_header,
                        },
                    )
                )

    return records[:limit]


def parse_open_us_law_parquet(
    parquet_bytes: bytes,
    *,
    state: StateRegistryEntry,
    filename: str,
    parquet_url: str,
    limit: int = 5,
    since_date: date | None = None,
    until_date: date | None = None,
    last_modified_header: str | None = None,
    start_row_offset: int = 0,
) -> list[RawLegalRecord]:
    """Synchronously read an Open US Law parquet buffer and extract up to `limit` records."""
    if not parquet_bytes:
        return []
    pf = pq.ParquetFile(io.BytesIO(parquet_bytes))
    return _extract_records_from_parquet_file(
        pf,
        state=state,
        filename=filename,
        parquet_url=parquet_url,
        limit=limit,
        since_date=since_date,
        until_date=until_date,
        last_modified_header=last_modified_header,
        start_row_offset=start_row_offset,
    )


def parse_open_us_law_parquet_path(
    parquet_path: Path,
    *,
    state: StateRegistryEntry,
    filename: str,
    parquet_url: str,
    limit: int = 5,
    since_date: date | None = None,
    until_date: date | None = None,
    last_modified_header: str | None = None,
    start_row_offset: int = 0,
) -> list[RawLegalRecord]:
    """Read an Open US Law parquet directly from disk without buffering whole file in RAM."""
    pf = pq.ParquetFile(parquet_path)
    return _extract_records_from_parquet_file(
        pf,
        state=state,
        filename=filename,
        parquet_url=parquet_url,
        limit=limit,
        since_date=since_date,
        until_date=until_date,
        last_modified_header=last_modified_header,
        start_row_offset=start_row_offset,
    )


class OpenUSLawSource:
    """50-state Parquet dataset adapter backed by oss-data-us.vaquill.ai."""

    source_name: str = "open_us_law"

    def __init__(
        self,
        http_client: ResilientHttpClient,
        *,
        index_url: str = OPEN_US_LAW_INDEX_URL,
        max_parquet_bytes: int = MAX_PARQUET_BYTES,
        cache_dir: Path | None = None,
    ) -> None:
        self._http = http_client
        self._index_url = index_url
        self._max_parquet_bytes = max_parquet_bytes
        self._cache_dir = cache_dir
        self._index_cache: dict[str, dict[str, Any]] | None = None
        self._index_lock = asyncio.Lock()

    async def _get_file_index(self) -> dict[str, dict[str, Any]]:
        if self._index_cache is not None:
            return self._index_cache
        async with self._index_lock:
            if self._index_cache is not None:
                return self._index_cache
            payload = await self._http.get_json(self._index_url)
            files_list = payload.get("files") if isinstance(payload, dict) else []
            index: dict[str, dict[str, Any]] = {}
            if isinstance(files_list, list):
                for entry in files_list:
                    if isinstance(entry, dict) and entry.get("file") and entry.get("url"):
                        index[str(entry["file"])] = entry
            self._index_cache = index
            return self._index_cache

    def _select_state_files(
        self,
        file_index: dict[str, dict[str, Any]],
        state_code: str,
        *,
        include_all_files: bool = False,
    ) -> list[dict[str, Any]]:
        st = state_code.lower()
        ordered_candidates = (
            f"us_{st}_statutes.parquet",
            f"us_{st}_constitutions.parquet",
            f"us_{st}_regulations.parquet",
        )
        if include_all_files:
            return [
                file_index[name]
                for name in ordered_candidates
                if name in file_index
            ]

        statutes_name = ordered_candidates[0]
        if statutes_name in file_index:
            return [file_index[statutes_name]]

        return [
            file_index[name]
            for name in ordered_candidates[1:]
            if name in file_index
        ]

    async def _fetch_or_load_parquet(
        self,
        *,
        filename: str,
        parquet_url: str,
        declared_bytes: int | None,
        cache_dir: Path | None,
    ) -> tuple[bytes | None, Path | None, str | None]:
        """Return (raw_bytes_or_none, local_path_or_none, last_modified_header)."""
        effective_cache = cache_dir or self._cache_dir
        if effective_cache is not None:
            pq_dir = effective_cache / "open_us_law"
            pq_dir.mkdir(parents=True, exist_ok=True)
            local_path = pq_dir / filename
            meta_path = pq_dir / f"{filename}.meta.json"
            if local_path.is_file() and local_path.stat().st_size > 0:
                meta_lm: str | None = None
                expected_size_ok = True
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        meta_lm = meta.get("last_modified")
                        if (
                            isinstance(declared_bytes, int)
                            and meta.get("bytes")
                            and int(meta["bytes"]) != declared_bytes
                        ):
                            expected_size_ok = False
                    except Exception:
                        pass
                if expected_size_ok:
                    return None, local_path, meta_lm

            resp = await self._http.get(
                parquet_url, max_bytes=self._max_parquet_bytes
            )
            last_mod = resp.headers.get("Last-Modified")
            tmp_path = pq_dir / f".{filename}.tmp"
            await asyncio.to_thread(tmp_path.write_bytes, resp.content)
            tmp_path.replace(local_path)
            meta_payload = {
                "filename": filename,
                "url": parquet_url,
                "bytes": len(resp.content),
                "last_modified": last_mod,
            }
            meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")
            return None, local_path, last_mod

        resp = await self._http.get(parquet_url, max_bytes=self._max_parquet_bytes)
        return resp.content, None, resp.headers.get("Last-Modified")

    async def fetch_state(
        self,
        state: StateRegistryEntry,
        *,
        limit: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
        include_all_files: bool = False,
        cache_dir: Path | None = None,
        start_row_offset: int = 0,
        batch_callback: Callable[[Sequence[RawLegalRecord]], Awaitable[None]] | None = None,
        batch_size: int = 250,
    ) -> list[RawLegalRecord]:
        file_index = await self._get_file_index()
        candidates = self._select_state_files(
            file_index, state.code, include_all_files=include_all_files
        )
        if not candidates:
            return []

        # Allocate quota across statutes / constitutions / regulations when multi-file is enabled
        file_quotas: list[tuple[dict[str, Any], int]] = []
        if include_all_files and len(candidates) > 1 and limit >= 20:
            secondary_count = len(candidates) - 1
            secondary_quota = min(max(5, limit // 10), 50)
            primary_quota = max(1, limit - secondary_quota * secondary_count)
            file_quotas.append((candidates[0], primary_quota))
            for sec in candidates[1:]:
                file_quotas.append((sec, secondary_quota))
        else:
            for entry in candidates:
                file_quotas.append((entry, limit))

        records: list[RawLegalRecord] = []
        for idx, (entry, quota) in enumerate(file_quotas):
            remaining_total = limit - len(records)
            if remaining_total <= 0:
                break
            target_for_file = min(quota, remaining_total)
            filename = str(entry["file"])
            parquet_url = str(entry["url"])
            declared_bytes = entry.get("bytes")
            if isinstance(declared_bytes, int) and declared_bytes > self._max_parquet_bytes:
                logger.warning(
                    "Skipping oversized Open US Law parquet %s (%d bytes)",
                    filename,
                    declared_bytes,
                )
                continue

            raw_bytes, local_path, last_mod = await self._fetch_or_load_parquet(
                filename=filename,
                parquet_url=parquet_url,
                declared_bytes=declared_bytes if isinstance(declared_bytes, int) else None,
                cache_dir=cache_dir,
            )
            file_offset = start_row_offset if idx == 0 else 0
            if local_path is not None:
                parsed = await asyncio.to_thread(
                    parse_open_us_law_parquet_path,
                    local_path,
                    state=state,
                    filename=filename,
                    parquet_url=parquet_url,
                    limit=target_for_file,
                    since_date=since_date,
                    until_date=until_date,
                    last_modified_header=last_mod,
                    start_row_offset=file_offset,
                )
            else:
                parsed = await asyncio.to_thread(
                    parse_open_us_law_parquet,
                    raw_bytes or b"",
                    state=state,
                    filename=filename,
                    parquet_url=parquet_url,
                    limit=target_for_file,
                    since_date=since_date,
                    until_date=until_date,
                    last_modified_header=last_mod,
                    start_row_offset=file_offset,
                )

            if batch_callback is not None:
                for start in range(0, len(parsed), batch_size):
                    await batch_callback(parsed[start : start + batch_size])
            records.extend(parsed)

        return records[:limit]
