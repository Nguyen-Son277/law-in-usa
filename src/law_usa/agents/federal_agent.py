from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from law_usa.agents.base import (
    AgentCollectionOutput,
    AgentTask,
    BaseCollectionAgent,
    BatchFlushCallback,
)
from law_usa.models import RawLegalRecord
from law_usa.sources.ecfr import ECFRSource
from law_usa.sources.federal_register import FederalRegisterSource
from law_usa.sources.govinfo import GovInfoStatuteSource
from law_usa.sources.http_client import ResilientHttpClient

logger = logging.getLogger(__name__)


class FederalLawAgent(BaseCollectionAgent):
    """Collects US federal regulations (eCFR), rules/EOs (Federal Register), and statutes (USCODE/PLAW)."""

    name: str = "FederalLawAgent"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._ecfr = ECFRSource(http_client)
        self._federal_register = FederalRegisterSource(http_client)
        self._govinfo = GovInfoStatuteSource(http_client)

    async def collect(
        self,
        task: AgentTask,
        *,
        existing_checkpoints: dict[str, str] | None = None,
        batch_callback: BatchFlushCallback | None = None,
        existing_ids: set[str] | None = None,
    ) -> AgentCollectionOutput:
        limit = task.limit_per_source
        since = task.since_date
        until = task.until_date
        streamed_count = 0

        async def _forward_batch(
            source_key: str, batch: Sequence[RawLegalRecord]
        ) -> None:
            nonlocal streamed_count
            if not batch or batch_callback is None:
                return
            dates = [
                r.effective_or_decision_date
                for r in batch
                if r.effective_or_decision_date is not None
            ]
            cp = {
                source_key: {
                    "cursor_value": batch[-1].raw_identifier,
                    "last_document_date": max(dates) if dates else None,
                    "records_ingested": len(batch),
                }
            }
            streamed_count += len(batch)
            await batch_callback(batch, cp)

        def _cb(source_key: str):
            if batch_callback is None:
                return None

            async def _inner(batch: Sequence[RawLegalRecord]) -> None:
                await _forward_batch(source_key, batch)

            return _inner

        source_jobs = [
            (
                "federal:ecfr",
                self._ecfr.fetch(
                    limit=limit,
                    since_date=since,
                    until_date=until,
                    batch_callback=_cb("federal:ecfr"),
                ),
            ),
            (
                "federal:federal_register",
                self._federal_register.fetch(
                    limit=limit,
                    since_date=since,
                    until_date=until,
                    existing_ids=existing_ids,
                    batch_callback=_cb("federal:federal_register"),
                ),
            ),
            (
                "federal:govinfo_uscode",
                self._govinfo.fetch_uscode(
                    limit=limit,
                    since_date=since,
                    until_date=until,
                    batch_callback=_cb("federal:govinfo_uscode"),
                ),
            ),
            (
                "federal:govinfo_plaw",
                self._govinfo.fetch_public_laws(
                    limit=limit,
                    since_date=since,
                    until_date=until,
                    existing_ids=existing_ids,
                    batch_callback=_cb("federal:govinfo_plaw"),
                ),
            ),
        ]

        results = await asyncio.gather(
            *(coro for _, coro in source_jobs), return_exceptions=True
        )

        records: list[RawLegalRecord] = []
        errors: list[dict[str, Any]] = []
        checkpoints: dict[str, dict[str, Any]] = {}

        for (source_key, _), outcome in zip(source_jobs, results, strict=True):
            if isinstance(outcome, Exception):
                logger.warning("Federal source %s failed: %s", source_key, outcome)
                errors.append(
                    {
                        "agent": self.name,
                        "source_key": source_key,
                        "error": str(outcome),
                    }
                )
                continue

            if batch_callback is None:
                records.extend(outcome)
            dates = [
                r.effective_or_decision_date
                for r in outcome
                if r.effective_or_decision_date is not None
            ]
            checkpoints[source_key] = {
                "cursor_value": outcome[-1].raw_identifier if outcome else "",
                "last_document_date": max(dates) if dates else None,
                "records_ingested": len(outcome),
            }

        return AgentCollectionOutput(
            records=records,
            errors=errors,
            checkpoints=checkpoints,
            streamed_count=streamed_count,
        )
