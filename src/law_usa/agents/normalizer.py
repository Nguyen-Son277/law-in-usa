from __future__ import annotations

import email.utils
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from law_usa.models import (
    ESTIMATED_FALLBACK_DATE,
    DatePrecision,
    NormalizedLegalDocument,
    RawLegalRecord,
    sanitize_metadata,
)


class NormalizationBatchResult(BaseModel):
    """Result of validating and deduplicating a batch of RawLegalRecord objects."""

    documents: list[NormalizedLegalDocument] = Field(default_factory=list)
    rejected: list[dict[str, Any]] = Field(default_factory=list)


def parse_http_or_iso_date(value: Any) -> date | None:
    """Parse an ISO date/datetime or RFC-2822 HTTP Last-Modified header into a date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    # Try ISO format first (YYYY-MM-DD or full ISO timestamp)
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        pass
    # Try RFC 2822 HTTP date (e.g., 'Wed, 30 Jul 2025 21:12:40 GMT')
    try:
        dt = email.utils.parsedate_to_datetime(cleaned)
        return dt.date()
    except (TypeError, ValueError):
        return None


class ValidationNormalizerAgent:
    """Validates, normalizes, and deduplicates RawLegalRecord batches."""

    name: str = "ValidationNormalizerAgent"

    def normalize_record(self, raw: RawLegalRecord) -> NormalizedLegalDocument:
        """Convert a RawLegalRecord into a validated NormalizedLegalDocument."""
        prepared = raw
        if raw.effective_or_decision_date is None:
            meta = sanitize_metadata(dict(raw.raw_metadata))
            parsed_last_mod = parse_http_or_iso_date(meta.get("last_modified"))
            resolved = parsed_last_mod or ESTIMATED_FALLBACK_DATE
            if parsed_last_mod is not None:
                meta["last_modified"] = parsed_last_mod.isoformat()
            prepared = raw.model_copy(
                update={
                    "effective_or_decision_date": resolved,
                    "date_precision": DatePrecision.ESTIMATED,
                    "raw_metadata": meta,
                }
            )
        return NormalizedLegalDocument.from_raw(prepared)

    def normalize_batch(
        self, records: Sequence[RawLegalRecord]
    ) -> NormalizationBatchResult:
        """Validate all records, isolate invalid ones, and deduplicate by canonical key."""
        deduped: dict[tuple[str, str, str], NormalizedLegalDocument] = {}
        rejected: list[dict[str, Any]] = []

        for raw in records:
            try:
                doc = self.normalize_record(raw)
            except (ValidationError, ValueError) as exc:
                rejected.append(
                    {
                        "source_name": raw.source_name,
                        "jurisdiction": raw.jurisdiction,
                        "raw_identifier": raw.raw_identifier,
                        "source_url": str(raw.source_url),
                        "error": str(exc),
                    }
                )
                continue
            key = (doc.jurisdiction, str(doc.doc_type), doc.canonical_id)
            deduped[key] = doc

        return NormalizationBatchResult(
            documents=list(deduped.values()),
            rejected=rejected,
        )
