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
from law_usa.sources.govinfo import GovInfoUSCourtsSource
from law_usa.sources.http_client import ResilientHttpClient
from law_usa.sources.scotus import SCOTUSSlipOpinionSource

logger = logging.getLogger(__name__)


class CaseLawAgent(BaseCollectionAgent):
    """Collects latest and historical US lawsuits and court opinions from GovInfo USCOURTS and SCOTUS."""

    name: str = "CaseLawAgent"

    def __init__(self, http_client: ResilientHttpClient) -> None:
        self._uscourts = GovInfoUSCourtsSource(http_client)
        self._scotus = SCOTUSSlipOpinionSource(http_client)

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

        def _cb(source_key: str):
            if batch_callback is None:
                return None

            async def _inner(batch: Sequence[RawLegalRecord]) -> None:
                nonlocal streamed_count
                if not batch:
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

            return _inner

        source_jobs = [
            (
                "cases:govinfo_uscourts",
                self._uscourts.fetch(
                    limit=limit,
                    since_date=since,
                    until_date=until,
                    existing_ids=existing_ids,
                    batch_callback=_cb("cases:govinfo_uscourts"),
                ),
            ),
            (
                "cases:scotus",
                self._scotus.fetch(
                    limit=limit,
                    since_date=since,
                    until_date=until,
                    existing_ids=existing_ids,
                    batch_callback=_cb("cases:scotus"),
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
                logger.warning("Case source %s failed: %s", source_key, outcome)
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
