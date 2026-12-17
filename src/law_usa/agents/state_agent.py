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
from law_usa.agents.state_registry import StateRegistryEntry, resolve_states
from law_usa.models import RawLegalRecord
from law_usa.sources.cornell_state import CornellStateRegulationSource
from law_usa.sources.http_client import ResilientHttpClient
from law_usa.sources.open_us_law import OpenUSLawSource
from law_usa.sources.state_statutes import StateStatuteSource

logger = logging.getLogger(__name__)


def _parse_row_offset(cursor: str | None) -> int:
    if not cursor:
        return 0
    if cursor.startswith("row_offset="):
        try:
            return max(0, int(cursor.split("=", 1)[1].strip()))
        except ValueError:
            return 0
    return 0


class StateLawAgent(BaseCollectionAgent):
    """Collects state laws across all 50 US states (Open US Law Parquet + StateStatute + Cornell)."""

    name: str = "StateLawAgent"

    def __init__(
        self,
        http_client: ResilientHttpClient,
        *,
        openstates_api_key: str | None = None,
        max_state_concurrency: int = 6,
    ) -> None:
        self._open_us_law = OpenUSLawSource(http_client)
        self._statutes = StateStatuteSource(
            http_client, openstates_api_key=openstates_api_key
        )
        self._cornell = CornellStateRegulationSource(http_client)
        self._max_state_concurrency = max(1, max_state_concurrency)

    async def _collect_single_state(
        self,
        state: StateRegistryEntry,
        *,
        limit: int,
        task: AgentTask,
        semaphore: asyncio.Semaphore,
        batch_callback: BatchFlushCallback | None = None,
        start_row_offset: int = 0,
    ) -> tuple[str, list[RawLegalRecord], list[dict[str, Any]], int, dict[str, Any]]:
        async with semaphore:
            state_records: list[RawLegalRecord] = []
            source_errors: list[dict[str, Any]] = []
            streamed_for_state = 0
            open_count = 0
            last_id = ""
            max_doc_date = None

            async def _flush(batch: Sequence[RawLegalRecord]) -> None:
                nonlocal streamed_for_state, last_id, max_doc_date
                if not batch:
                    return
                last_id = batch[-1].raw_identifier
                for r in batch:
                    if r.effective_or_decision_date is not None:
                        if (
                            max_doc_date is None
                            or r.effective_or_decision_date > max_doc_date
                        ):
                            max_doc_date = r.effective_or_decision_date
                if batch_callback is not None:
                    streamed_for_state += len(batch)
                    await batch_callback(batch, None)
                else:
                    state_records.extend(batch)

            try:
                open_records = await self._open_us_law.fetch_state(
                    state,
                    limit=limit,
                    since_date=task.since_date,
                    until_date=task.until_date,
                    include_all_files=task.include_all_state_files,
                    cache_dir=task.cache_dir,
                    start_row_offset=start_row_offset,
                    batch_callback=_flush if batch_callback is not None else None,
                    batch_size=task.batch_size,
                )
                open_count = len(open_records)
                if batch_callback is None:
                    await _flush(open_records)
            except Exception as exc:
                logger.warning("Open US Law failed for %s: %s", state.code, exc)
                source_errors.append(
                    {
                        "agent": self.name,
                        "source_key": f"state:{state.code}:open_us_law",
                        "jurisdiction": state.jurisdiction,
                        "error": str(exc),
                    }
                )

            # Cap web-scraped enrichment politely during large Parquet backfills
            web_limit = min(limit, 15) if limit > 25 else limit

            if (
                state.public_law_url
                or state.onecle_slug
                or self._statutes._openstates is not None
            ):
                try:
                    stat_records = await self._statutes.fetch_state(
                        state, limit=web_limit, since_date=task.since_date
                    )
                    if stat_records:
                        await _flush(stat_records)
                except Exception as exc:
                    logger.warning("State statutes failed for %s: %s", state.code, exc)
                    source_errors.append(
                        {
                            "agent": self.name,
                            "source_key": f"state:{state.code}:statutes",
                            "jurisdiction": state.jurisdiction,
                            "error": str(exc),
                        }
                    )

            try:
                reg_records = await self._cornell.fetch_state(
                    state, limit=web_limit, since_date=task.since_date
                )
                if reg_records:
                    await _flush(reg_records)
            except Exception as exc:
                logger.debug(
                    "Optional Cornell enrichment skipped/failed for %s: %s",
                    state.code,
                    exc,
                )
                source_errors.append(
                    {
                        "agent": self.name,
                        "source_key": f"state:{state.code}:cornell",
                        "jurisdiction": state.jurisdiction,
                        "error": str(exc),
                    }
                )

            total_for_state = streamed_for_state if batch_callback is not None else len(state_records)
            state_errors = source_errors if total_for_state == 0 else []
            cp_info = {
                "cursor_value": last_id,
                "last_document_date": max_doc_date,
                "records_ingested": total_for_state,
                "open_us_law_count": open_count,
            }
            return state.code, state_records, state_errors, streamed_for_state, cp_info

    async def collect(
        self,
        task: AgentTask,
        *,
        existing_checkpoints: dict[str, str] | None = None,
        batch_callback: BatchFlushCallback | None = None,
        existing_ids: set[str] | None = None,
    ) -> AgentCollectionOutput:
        states = resolve_states(task.states)
        semaphore = asyncio.Semaphore(self._max_state_concurrency)
        cp_map = existing_checkpoints or {}

        results = await asyncio.gather(
            *(
                self._collect_single_state(
                    state,
                    limit=task.limit_per_source,
                    task=task,
                    semaphore=semaphore,
                    batch_callback=batch_callback,
                    start_row_offset=_parse_row_offset(
                        cp_map.get(f"state:{state.code}:open_us_law")
                    )
                    if task.include_all_state_files and task.resume_from_checkpoint
                    else 0,
                )
                for state in states
            ),
            return_exceptions=True,
        )

        records: list[RawLegalRecord] = []
        errors: list[dict[str, Any]] = []
        checkpoints: dict[str, dict[str, Any]] = {}
        total_streamed = 0

        for state, outcome in zip(states, results, strict=True):
            if isinstance(outcome, Exception):
                logger.warning(
                    "State collection task failed for %s: %s", state.code, outcome
                )
                errors.append(
                    {
                        "agent": self.name,
                        "source_key": f"state:{state.code}",
                        "jurisdiction": state.jurisdiction,
                        "error": str(outcome),
                    }
                )
                continue

            code, st_records, st_errors, st_streamed, cp_info = outcome
            records.extend(st_records)
            errors.extend(st_errors)
            total_streamed += st_streamed

            checkpoints[f"state:{code}"] = {
                "cursor_value": cp_info["cursor_value"],
                "last_document_date": cp_info["last_document_date"],
                "records_ingested": cp_info["records_ingested"],
            }

        return AgentCollectionOutput(
            records=records,
            errors=errors,
            checkpoints=checkpoints,
            streamed_count=total_streamed,
        )
