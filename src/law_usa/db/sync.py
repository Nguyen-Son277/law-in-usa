"""Bulk corpus sync: push local PostgreSQL legal_documents to a remote law-in-usa API over HTTPS.

Documents are streamed with a keyset cursor (``WHERE id > last_id ORDER BY id LIMIT n``), serialized
as gzip-compressed JSON and upserted remotely through ``POST /v1/admin/documents/import``
(idempotent ``ON CONFLICT`` on ``(jurisdiction, doc_type, canonical_id)``; content_hash preserved).
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

import httpx
import psycopg
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

IMPORT_PATH = "/v1/admin/documents/import"

_SELECT_BATCH_SQL = """
SELECT
    id, jurisdiction, doc_type, doc_subtype, canonical_id, citation, docket_number, title,
    effective_or_decision_date, date_precision, source_name, source_url, court_or_agency,
    parties, summary, content_text, citations_referenced, raw_metadata, content_hash
FROM legal_documents
WHERE id > %s
ORDER BY id ASC
LIMIT %s
""".strip()

_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504, 520, 522, 524, 530})
# Uncompressed JSON budget per request (server accepts up to 128 MB decompressed).
DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024


def _split_by_size(
    rows: list[tuple[Any, ...]], items: list[dict[str, Any]], max_bytes: int
) -> list[tuple[list[tuple[Any, ...]], list[dict[str, Any]]]]:
    """Greedily group items so each request's uncompressed JSON stays under max_bytes."""
    groups: list[tuple[list[tuple[Any, ...]], list[dict[str, Any]]]] = []
    cur_rows: list[tuple[Any, ...]] = []
    cur_items: list[dict[str, Any]] = []
    cur_size = 0
    for row, item in zip(rows, items, strict=True):
        size = len(json.dumps(item, ensure_ascii=False, default=_json_default).encode("utf-8"))
        if cur_items and cur_size + size > max_bytes:
            groups.append((cur_rows, cur_items))
            cur_rows, cur_items, cur_size = [], [], 0
        cur_rows.append(row)
        cur_items.append(item)
        cur_size += size
    if cur_items:
        groups.append((cur_rows, cur_items))
    return groups


class SyncPushError(RuntimeError):
    """Raised when the remote import endpoint rejects the sync irrecoverably."""


class SyncBatchResult(BaseModel):
    batch_index: int
    first_id: int
    last_id: int
    sent: int
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    gzip_bytes: int = 0
    attempts: int = 1


class SyncReport(BaseModel):
    target_url: str
    batches: int = 0
    sent: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    rejected_errors: list[str] = Field(default_factory=list)
    last_id: int = 0
    gzip_bytes: int = 0
    elapsed_seconds: float = 0.0
    remote_total_documents: int | None = None
    dry_run: bool = False


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Unserializable value of type {type(value).__name__}")


def row_to_import_item(row: tuple[Any, ...]) -> dict[str, Any]:
    """Map a legal_documents row to a NormalizedLegalDocument-compatible JSON dict."""
    return {
        "jurisdiction": row[1],
        "doc_type": row[2],
        "doc_subtype": row[3],
        "canonical_id": row[4],
        "citation": row[5],
        "docket_number": row[6],
        "title": row[7],
        "effective_or_decision_date": row[8].isoformat() if row[8] is not None else None,
        "date_precision": row[9],
        "source_name": row[10],
        "source_url": row[11],
        "court_or_agency": row[12],
        "parties": list(row[13] or []),
        "summary": row[14] or "",
        "content_text": row[15],
        "citations_referenced": list(row[16] or []),
        "raw_metadata": dict(row[17] or {}),
        "content_hash": (row[18] or "").strip(),
    }


def encode_import_payload(items: list[dict[str, Any]], *, run_analyze: bool = False) -> bytes:
    body = json.dumps(
        {"items": items, "run_analyze": run_analyze},
        ensure_ascii=False,
        default=_json_default,
        separators=(",", ":"),
    ).encode("utf-8")
    return gzip.compress(body, compresslevel=6)


class CorpusSyncPusher:
    """Streams local documents in batches to a remote import endpoint with retry/backoff."""

    def __init__(
        self,
        database_url: str,
        target_url: str,
        admin_token: str | None,
        *,
        batch_size: int = 250,
        timeout_seconds: float = 120.0,
        max_retries: int = 6,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    ) -> None:
        if not 1 <= batch_size <= 500:
            raise ValueError("batch_size must be between 1 and 500")
        self._max_request_bytes = max(1024, int(max_request_bytes))
        self._database_url = database_url
        self._target_url = target_url.rstrip("/")
        self._admin_token = (admin_token or "").strip()
        self._batch_size = batch_size
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._http_client = http_client
        self._sleep = sleep

    @property
    def import_url(self) -> str:
        return f"{self._target_url}{IMPORT_PATH}"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Content-Encoding": "gzip",
            "Accept": "application/json",
        }
        if self._admin_token:
            headers["X-Admin-Token"] = self._admin_token
        return headers

    def _post_with_retry(self, client: httpx.Client, body: bytes) -> tuple[dict[str, Any], int]:
        last_error = ""
        for attempt in range(self._max_retries + 1):
            try:
                resp = client.post(self.import_url, content=body, headers=self._headers())
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json(), attempt + 1
                    except ValueError as exc:
                        last_error = f"non-JSON 200 response: {exc}"
                elif resp.status_code in _RETRYABLE_STATUS:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                else:
                    raise SyncPushError(
                        f"Remote import rejected batch with HTTP {resp.status_code}: "
                        f"{resp.text[:300]}"
                    )
            if attempt < self._max_retries:
                delay = min(2.0 * (2**attempt), 60.0)
                logger.warning(
                    "Sync batch failed (%s); retrying in %.0fs (%d/%d)",
                    last_error,
                    delay,
                    attempt + 1,
                    self._max_retries,
                )
                self._sleep(delay)
        raise SyncPushError(f"Remote import failed after retries: {last_error}")

    def count_pending(self, start_id: int = 0) -> int:
        with psycopg.connect(self._database_url) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM legal_documents WHERE id > %s", (start_id,)
            ).fetchone()
        return int(row[0]) if row else 0

    def _send_group(
        self,
        client: httpx.Client,
        report: SyncReport,
        rows: list[tuple[Any, ...]],
        items: list[dict[str, Any]],
        dry_run: bool,
        on_batch: Callable[[SyncBatchResult, SyncReport], None] | None,
        t0: float,
    ) -> None:
        body = encode_import_payload(items)
        batch = SyncBatchResult(
            batch_index=report.batches,
            first_id=int(rows[0][0]),
            last_id=int(rows[-1][0]),
            sent=len(items),
            gzip_bytes=len(body),
        )
        if not dry_run:
            result, attempts = self._post_with_retry(client, body)
            batch.inserted = int(result.get("inserted", 0))
            batch.updated = int(result.get("updated", 0))
            batch.unchanged = int(result.get("unchanged", 0))
            batch.rejected = int(result.get("rejected", 0))
            batch.attempts = attempts
            for err in result.get("errors") or []:
                if len(report.rejected_errors) < 50:
                    report.rejected_errors.append(str(err)[:300])
        report.batches += 1
        report.sent += batch.sent
        report.inserted += batch.inserted
        report.updated += batch.updated
        report.unchanged += batch.unchanged
        report.rejected += batch.rejected
        report.gzip_bytes += batch.gzip_bytes
        report.last_id = batch.last_id
        report.elapsed_seconds = round(time.perf_counter() - t0, 2)
        if on_batch is not None:
            on_batch(batch, report)

    def push(
        self,
        *,
        start_id: int = 0,
        limit: int = 0,
        dry_run: bool = False,
        on_batch: Callable[[SyncBatchResult, SyncReport], None] | None = None,
    ) -> SyncReport:
        report = SyncReport(target_url=self._target_url, last_id=start_id, dry_run=dry_run)
        t0 = time.perf_counter()
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=httpx.Timeout(self._timeout, connect=20.0)
        )
        last_id = start_id
        try:
            with psycopg.connect(self._database_url) as conn:
                while True:
                    size = self._batch_size
                    if limit > 0:
                        size = min(size, limit - report.sent)
                        if size <= 0:
                            break
                    rows = conn.execute(_SELECT_BATCH_SQL, (last_id, size)).fetchall()
                    if not rows:
                        break
                    items = [row_to_import_item(r) for r in rows]
                    for group_rows, group_items in _split_by_size(
                        rows, items, self._max_request_bytes
                    ):
                        self._send_group(
                            client, report, group_rows, group_items, dry_run, on_batch, t0
                        )
                    last_id = int(rows[-1][0])
                    report.last_id = last_id

            if not dry_run and report.sent > 0:
                # Final empty batch refreshes planner statistics remotely (ANALYZE) and reports total.
                result, _ = self._post_with_retry(
                    client, encode_import_payload([], run_analyze=True)
                )
                total = result.get("total_documents")
                report.remote_total_documents = int(total) if total is not None else None
        finally:
            if owns_client:
                client.close()
        report.elapsed_seconds = round(time.perf_counter() - t0, 2)
        return report
