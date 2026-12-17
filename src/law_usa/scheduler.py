from __future__ import annotations

import asyncio
import logging
import signal
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from croniter import croniter
from pydantic import BaseModel

from law_usa.agents.coordinator import CollectionCoordinator, CoordinatorReport
from law_usa.config import Settings, get_settings
from law_usa.db.pool import create_async_pool
from law_usa.embeddings.config_store import EmbeddingConfigStore
from law_usa.embeddings.indexer import EmbeddingIndexer, EmbeddingJobReport

logger = logging.getLogger(__name__)

# Stable 64-bit PostgreSQL advisory lock key unique to law-in-usa scheduled sync
SCHEDULER_ADVISORY_LOCK_ID = 784219001


class ScheduleCycleResult(BaseModel):
    """Outcome of a single scheduled collection (+ optional embedding) cycle."""

    started_at: datetime
    finished_at: datetime
    skipped_locked: bool = False
    collection_report: CoordinatorReport | None = None
    embedding_report: EmbeddingJobReport | None = None
    embedding_skipped_reason: str | None = None


def compute_next_run_time(
    *,
    cron_expression: str | None = None,
    interval_hours: float | None = None,
    tz_name: str = "Asia/Ho_Chi_Minh",
    now: datetime | None = None,
) -> datetime:
    """Compute the next timezone-aware run timestamp for cron or interval schedules."""
    tz = ZoneInfo(tz_name)
    base = now.astimezone(tz) if now is not None else datetime.now(tz)
    if cron_expression:
        if not croniter.is_valid(cron_expression):
            raise ValueError(f"Invalid 5-field cron expression: '{cron_expression}'")
        it = croniter(cron_expression, base)
        nxt: datetime = it.get_next(datetime)
        return nxt if nxt.tzinfo is not None else nxt.replace(tzinfo=tz)
    if interval_hours is not None:
        if interval_hours <= 0:
            raise ValueError("interval_hours must be > 0")
        return base + timedelta(hours=interval_hours)
    raise ValueError("Either cron_expression or interval_hours must be specified")


class CollectionScheduler:
    """Production cron/interval scheduler with PostgreSQL advisory locking and optional auto-embedding."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        coordinator: CollectionCoordinator | None = None,
        lock_id: int = SCHEDULER_ADVISORY_LOCK_ID,
    ) -> None:
        self._settings = settings or get_settings()
        self._coordinator = coordinator
        self._lock_id = lock_id

    async def run_cycle(
        self,
        *,
        scope: str = "all",
        states: list[str] | None = None,
        limit_per_source: int = 25,
        since_date: date | None = None,
        include_all_state_files: bool = False,
        embed_after_collect: bool = True,
        embed_limit: int = 0,
    ) -> ScheduleCycleResult:
        tz_utc = ZoneInfo("UTC")
        started_at = datetime.now(tz_utc)

        pool = create_async_pool(self._settings.database_url, min_size=1, max_size=4)
        await pool.open()
        try:
            async with pool.connection() as lock_conn:
                cur = await lock_conn.execute(
                    "SELECT pg_try_advisory_lock(%s)", (self._lock_id,)
                )
                row = await cur.fetchone()
                acquired = bool(row and row[0])
                if not acquired:
                    logger.warning(
                        "Skipping scheduled cycle: advisory lock %s is already held by another process.",
                        self._lock_id,
                    )
                    return ScheduleCycleResult(
                        started_at=started_at,
                        finished_at=datetime.now(tz_utc),
                        skipped_locked=True,
                    )

                try:
                    coord = self._coordinator or CollectionCoordinator(self._settings)
                    collection_report = await coord.run(
                        scope=scope,
                        states=states,
                        limit_per_source=limit_per_source,
                        since_date=since_date,
                        resume_from_checkpoint=True,
                        include_all_state_files=include_all_state_files,
                    )

                    embedding_report: EmbeddingJobReport | None = None
                    embed_skip: str | None = None
                    if embed_after_collect:
                        store = EmbeddingConfigStore(self._settings)
                        cfg = await store.get_async(pool)
                        if cfg.is_configured:
                            indexer = EmbeddingIndexer(
                                self._settings, config_store=store
                            )
                            embedding_report = await indexer.backfill_async(
                                pool, limit=embed_limit
                            )
                        else:
                            embed_skip = (
                                "Embedding provider not configured; skipped post-collection vector indexing."
                            )

                    return ScheduleCycleResult(
                        started_at=started_at,
                        finished_at=datetime.now(tz_utc),
                        skipped_locked=False,
                        collection_report=collection_report,
                        embedding_report=embedding_report,
                        embedding_skipped_reason=embed_skip,
                    )
                finally:
                    try:
                        await lock_conn.execute(
                            "SELECT pg_advisory_unlock(%s)", (self._lock_id,)
                        )
                    except Exception:
                        logger.debug("Advisory unlock failed on close", exc_info=True)
        finally:
            await pool.close()

    async def run_forever(
        self,
        *,
        cron_expression: str | None = "0 2 * * *",
        interval_hours: float | None = None,
        tz_name: str = "Asia/Ho_Chi_Minh",
        scope: str = "all",
        states: list[str] | None = None,
        limit_per_source: int = 25,
        since_date: date | None = None,
        include_all_state_files: bool = False,
        embed_after_collect: bool = True,
        run_immediately: bool = False,
    ) -> None:
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _signal_stop(*_: Any) -> None:
            logger.info("Received shutdown signal; stopping scheduler loop.")
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _signal_stop)
            except NotImplementedError:
                pass

        if run_immediately and not stop_event.is_set():
            logger.info("Running initial scheduled sync cycle immediately...")
            res = await self.run_cycle(
                scope=scope,
                states=states,
                limit_per_source=limit_per_source,
                since_date=since_date,
                include_all_state_files=include_all_state_files,
                embed_after_collect=embed_after_collect,
            )
            logger.info("Initial cycle finished: %s", res.model_dump(mode="json"))

        while not stop_event.is_set():
            next_run = compute_next_run_time(
                cron_expression=cron_expression,
                interval_hours=interval_hours,
                tz_name=tz_name,
            )
            now = datetime.now(ZoneInfo(tz_name))
            wait_seconds = max(1.0, (next_run - now).total_seconds())
            logger.info(
                "Next scheduled collection at %s (in %.0f seconds)",
                next_run.isoformat(),
                wait_seconds,
            )
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=wait_seconds)
                break
            except TimeoutError:
                pass

            if stop_event.is_set():
                break

            try:
                res = await self.run_cycle(
                    scope=scope,
                    states=states,
                    limit_per_source=limit_per_source,
                    since_date=since_date,
                    include_all_state_files=include_all_state_files,
                    embed_after_collect=embed_after_collect,
                )
                logger.info(
                    "Scheduled cycle finished (skipped_locked=%s, inserted=%s, updated=%s)",
                    res.skipped_locked,
                    res.collection_report.inserted if res.collection_report else 0,
                    res.collection_report.updated if res.collection_report else 0,
                )
            except Exception as exc:
                logger.exception("Scheduled cycle failed: %s", exc)
