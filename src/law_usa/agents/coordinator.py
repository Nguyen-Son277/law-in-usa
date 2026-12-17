from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from law_usa.agents.base import (
    AgentCollectionOutput,
    AgentMessage,
    AgentReport,
    AgentTask,
    BaseCollectionAgent,
)
from law_usa.agents.case_agent import CaseLawAgent
from law_usa.agents.federal_agent import FederalLawAgent
from law_usa.agents.normalizer import ValidationNormalizerAgent
from law_usa.agents.rate_limiter import DomainRateLimiter
from law_usa.agents.state_agent import StateLawAgent
from law_usa.config import Settings, get_settings
from law_usa.db.pool import create_async_pool
from law_usa.db.repository import AsyncLegalDocumentRepository, Checkpoint
from law_usa.models import DocType, RawLegalRecord
from law_usa.sources.http_client import ResilientHttpClient

logger = logging.getLogger(__name__)

VALID_SCOPES: frozenset[str] = frozenset({"all", "federal", "states", "cases"})


class CoordinatorReport(BaseModel):
    """Frozen end-to-end collection run report returned by CollectionCoordinator.run()."""

    run_id: UUID
    status: str
    total_fetched: int
    total_validated: int
    total_rejected: int
    inserted: int
    updated: int
    unchanged: int
    agent_reports: list[AgentReport] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class CollectionCoordinator:
    """Orchestrates multi-agent legal collection, streaming normalization, checkpointing, and upsert."""

    def __init__(
        self,
        settings: Settings | None = None,
        repository: AsyncLegalDocumentRepository | None = None,
        http_client: ResilientHttpClient | None = None,
        rate_limiter: DomainRateLimiter | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._repository = repository
        self._http_client = http_client
        self._rate_limiter = rate_limiter or DomainRateLimiter()
        self._normalizer = ValidationNormalizerAgent()

    def _build_agents(
        self, *, scope: str, http_client: ResilientHttpClient
    ) -> list[BaseCollectionAgent]:
        agents: list[BaseCollectionAgent] = []
        if scope in ("all", "federal"):
            agents.append(FederalLawAgent(http_client))
        if scope in ("all", "states"):
            agents.append(
                StateLawAgent(
                    http_client,
                    openstates_api_key=self._settings.openstates_api_key,
                )
            )
        if scope in ("all", "cases"):
            agents.append(CaseLawAgent(http_client))
        return agents

    async def _preload_checkpoints(
        self, agent_name: str, repo: AsyncLegalDocumentRepository
    ) -> dict[str, str]:
        existing_checkpoints: dict[str, str] = {}
        prefix_map = {
            "FederalLawAgent": "federal:",
            "StateLawAgent": "state:",
            "CaseLawAgent": "cases:",
        }
        try:
            cp = await repo.get_checkpoint(f"agent:{agent_name}")
            if cp is not None:
                existing_checkpoints[f"agent:{agent_name}"] = cp.cursor_value
            if hasattr(repo, "list_checkpoints"):
                prefix = prefix_map.get(agent_name, "")
                if prefix:
                    cps = await repo.list_checkpoints(prefix)
                    for key, item in cps.items():
                        existing_checkpoints[key] = item.cursor_value
        except Exception as exc:
            logger.debug("Checkpoint preload skipped for %s: %s", agent_name, exc)
        return existing_checkpoints

    async def _preload_existing_ids(
        self, agent_name: str, repo: AsyncLegalDocumentRepository
    ) -> set[str] | None:
        if not hasattr(repo, "get_existing_canonical_ids"):
            return None
        doc_type_map = {
            "FederalLawAgent": DocType.FEDERAL_LAW,
            "CaseLawAgent": DocType.CASE,
        }
        target_doc_type = doc_type_map.get(agent_name)
        if target_doc_type is None:
            return None
        try:
            return await repo.get_existing_canonical_ids(
                doc_type=str(target_doc_type), jurisdiction="US-FED"
            )
        except Exception as exc:
            logger.debug("Existing ID preload skipped for %s: %s", agent_name, exc)
            return None

    async def _run_agent(
        self,
        agent: BaseCollectionAgent,
        task: AgentTask,
        *,
        repo: AsyncLegalDocumentRepository,
        skip_existing: bool = False,
    ) -> tuple[AgentReport, list[dict[str, Any]]]:
        existing_checkpoints: dict[str, str] = {}
        if task.resume_from_checkpoint:
            existing_checkpoints = await self._preload_checkpoints(agent.name, repo)

        existing_ids: set[str] | None = None
        if skip_existing:
            existing_ids = await self._preload_existing_ids(agent.name, repo)

        dispatch_msg = AgentMessage(
            task_id=task.task_id,
            sender="CollectionCoordinator",
            recipient=agent.name,
            kind="collect_task",
            payload={"scope": task.scope, "limit_per_source": task.limit_per_source},
        )
        logger.debug("Dispatching message: %s", dispatch_msg.model_dump())

        flush_lock = asyncio.Lock()
        fetched_total = 0
        validated_total = 0
        rejected_total = 0
        inserted_total = 0
        updated_total = 0
        unchanged_total = 0
        rejection_errors: list[dict[str, Any]] = []
        last_canonical_id = ""
        max_doc_date: date | None = None

        async def _flush_batch(
            raw_records: Sequence[RawLegalRecord],
            checkpoints_update: dict[str, dict[str, Any]] | None = None,
        ) -> None:
            nonlocal fetched_total, validated_total, rejected_total
            nonlocal inserted_total, updated_total, unchanged_total
            nonlocal last_canonical_id, max_doc_date

            if not raw_records:
                return

            async with flush_lock:
                fetched_total += len(raw_records)
                norm_result = self._normalizer.normalize_batch(raw_records)
                validated_total += len(norm_result.documents)
                rejected_total += len(norm_result.rejected)
                for rej in norm_result.rejected:
                    rejection_errors.append(
                        {"agent": agent.name, "stage": "normalization", **rej}
                    )

                if norm_result.documents:
                    upsert_stats = await repo.upsert_batch(norm_result.documents)
                    inserted_total += upsert_stats.inserted
                    updated_total += upsert_stats.updated
                    unchanged_total += upsert_stats.unchanged
                    last_canonical_id = norm_result.documents[-1].canonical_id
                    for d in norm_result.documents:
                        if (
                            max_doc_date is None
                            or d.effective_or_decision_date > max_doc_date
                        ):
                            max_doc_date = d.effective_or_decision_date

                if checkpoints_update:
                    for source_key, cp_data in checkpoints_update.items():
                        try:
                            await repo.save_checkpoint(
                                Checkpoint(
                                    source_key=source_key,
                                    cursor_value=str(cp_data.get("cursor_value") or ""),
                                    last_document_date=cp_data.get("last_document_date"),
                                    records_ingested=int(
                                        cp_data.get("records_ingested") or 0
                                    ),
                                )
                            )
                        except Exception as exc:
                            logger.warning(
                                "Failed saving incremental checkpoint %s: %s",
                                source_key,
                                exc,
                            )

        collect_sig = inspect.signature(agent.collect)
        collect_kwargs: dict[str, Any] = {
            "existing_checkpoints": existing_checkpoints,
        }
        if "batch_callback" in collect_sig.parameters:
            collect_kwargs["batch_callback"] = _flush_batch
        if "existing_ids" in collect_sig.parameters:
            collect_kwargs["existing_ids"] = existing_ids

        output: AgentCollectionOutput = await agent.collect(task, **collect_kwargs)

        # Flush any records not already streamed via batch_callback
        if output.records:
            await _flush_batch(output.records, None)

        for source_key, cp_data in output.checkpoints.items():
            try:
                await repo.save_checkpoint(
                    Checkpoint(
                        source_key=source_key,
                        cursor_value=str(cp_data.get("cursor_value") or ""),
                        last_document_date=cp_data.get("last_document_date"),
                        records_ingested=int(cp_data.get("records_ingested") or 0),
                    )
                )
            except Exception as exc:
                logger.warning("Failed saving checkpoint %s: %s", source_key, exc)

        try:
            await repo.save_checkpoint(
                Checkpoint(
                    source_key=f"agent:{agent.name}",
                    cursor_value=last_canonical_id,
                    last_document_date=max_doc_date,
                    records_ingested=validated_total,
                )
            )
        except Exception as exc:
            logger.warning("Failed saving agent checkpoint %s: %s", agent.name, exc)

        combined_errors = list(output.errors) + rejection_errors
        report = AgentReport(
            agent_name=agent.name,
            fetched=fetched_total,
            validated=validated_total,
            rejected=rejected_total,
            inserted=inserted_total,
            updated=updated_total,
            unchanged=unchanged_total,
            errors=combined_errors,
        )
        return report, combined_errors

    async def run(
        self,
        *,
        scope: str = "all",
        states: list[str] | None = None,
        limit_per_source: int = 5,
        since_date: date | None = None,
        until_date: date | None = None,
        resume_from_checkpoint: bool = True,
        include_all_state_files: bool = False,
        cache_dir: Path | None = None,
        batch_size: int = 250,
        skip_existing: bool = False,
    ) -> CoordinatorReport:
        normalized_scope = scope.strip().lower()
        if normalized_scope not in VALID_SCOPES:
            raise ValueError(
                f"Invalid scope '{scope}': expected one of {sorted(VALID_SCOPES)}"
            )

        run_id = uuid4()
        owns_pool = self._repository is None
        pool = (
            create_async_pool(
                self._settings.database_url,
                min_size=self._settings.db_pool_min_size,
                max_size=self._settings.db_pool_max_size,
            )
            if owns_pool
            else None
        )

        owns_http = self._http_client is None
        http_client = (
            self._http_client
            if self._http_client is not None
            else ResilientHttpClient(
                rate_limiter=self._rate_limiter,
                timeout_seconds=self._settings.http_timeout_seconds,
                max_retries=self._settings.http_max_retries,
            )
        )

        agent_reports: list[AgentReport] = []
        all_errors: list[dict[str, Any]] = []
        run_created = False
        repo: AsyncLegalDocumentRepository | None = self._repository

        try:
            if pool is not None:
                await pool.open()
                repo = AsyncLegalDocumentRepository(pool)

            assert repo is not None
            await repo.create_run(
                run_id,
                {
                    "scope": normalized_scope,
                    "states": states,
                    "limit_per_source": limit_per_source,
                    "since_date": since_date.isoformat() if since_date else None,
                    "until_date": until_date.isoformat() if until_date else None,
                    "resume_from_checkpoint": resume_from_checkpoint,
                    "include_all_state_files": include_all_state_files,
                    "skip_existing": skip_existing,
                },
            )
            run_created = True

            effective_cache = (
                cache_dir
                if cache_dir is not None
                else (self._settings.data_cache_dir if limit_per_source >= 25 else None)
            )

            task = AgentTask(
                task_id=run_id,
                scope=normalized_scope,
                states=states,
                limit_per_source=limit_per_source,
                since_date=since_date,
                until_date=until_date,
                resume_from_checkpoint=resume_from_checkpoint,
                include_all_state_files=include_all_state_files,
                cache_dir=effective_cache,
                batch_size=batch_size,
            )

            agents = self._build_agents(scope=normalized_scope, http_client=http_client)
            outcomes = await asyncio.gather(
                *(
                    self._run_agent(
                        agent, task, repo=repo, skip_existing=skip_existing
                    )
                    for agent in agents
                ),
                return_exceptions=True,
            )

            for agent, outcome in zip(agents, outcomes, strict=True):
                if isinstance(outcome, Exception):
                    err = {"agent": agent.name, "error": str(outcome)}
                    all_errors.append(err)
                    agent_reports.append(
                        AgentReport(agent_name=agent.name, errors=[err])
                    )
                    continue
                rep, errs = outcome
                agent_reports.append(rep)
                all_errors.extend(errs)

            total_fetched = sum(r.fetched for r in agent_reports)
            total_validated = sum(r.validated for r in agent_reports)
            total_rejected = sum(r.rejected for r in agent_reports)
            inserted = sum(r.inserted for r in agent_reports)
            updated = sum(r.updated for r in agent_reports)
            unchanged = sum(r.unchanged for r in agent_reports)

            if inserted + updated >= 100 and hasattr(repo, "analyze_legal_documents"):
                try:
                    await repo.analyze_legal_documents()
                except Exception as exc:
                    logger.debug("Post-collection ANALYZE skipped: %s", exc)

            if not all_errors:
                status = "completed"
            elif total_validated > 0:
                status = "partial"
            else:
                status = "failed"

            stats_payload = {
                "total_fetched": total_fetched,
                "total_validated": total_validated,
                "total_rejected": total_rejected,
                "inserted": inserted,
                "updated": updated,
                "unchanged": unchanged,
            }
            await repo.finish_run(run_id, status, stats_payload, all_errors)

            return CoordinatorReport(
                run_id=run_id,
                status=status,
                total_fetched=total_fetched,
                total_validated=total_validated,
                total_rejected=total_rejected,
                inserted=inserted,
                updated=updated,
                unchanged=unchanged,
                agent_reports=agent_reports,
                errors=all_errors,
            )
        except Exception as exc:
            all_errors.append({"agent": "CollectionCoordinator", "error": str(exc)})
            if run_created and repo is not None:
                try:
                    await repo.finish_run(
                        run_id,
                        "failed",
                        {"total_fetched": 0, "total_validated": 0},
                        all_errors,
                    )
                except Exception:
                    logger.exception(
                        "Failed to record failed run status for %s", run_id
                    )
            raise
        finally:
            if owns_http:
                await http_client.aclose()
            if pool is not None:
                await pool.close()
