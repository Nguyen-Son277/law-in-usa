from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from law_usa.models import RawLegalRecord

BatchFlushCallback = Callable[
    [Sequence[RawLegalRecord], dict[str, dict[str, Any]] | None],
    Awaitable[None],
]


class AgentMessage(BaseModel):
    """Typed message exchanged between coordinator and worker agents."""

    task_id: UUID
    sender: str
    recipient: str
    kind: str
    payload: dict[str, Any] = Field(default_factory=dict)


class AgentTask(BaseModel):
    """Task directive assigned to a specialized collection agent."""

    task_id: UUID = Field(default_factory=uuid4)
    scope: str
    states: list[str] | None = None
    limit_per_source: int = Field(default=5, ge=1)
    since_date: date | None = None
    until_date: date | None = None
    resume_from_checkpoint: bool = True
    include_all_state_files: bool = False
    cache_dir: Path | None = None
    batch_size: int = Field(default=250, ge=1, le=5000)


class AgentReport(BaseModel):
    """Execution summary returned by a collection agent."""

    agent_name: str
    fetched: int = 0
    validated: int = 0
    rejected: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    errors: list[dict[str, Any]] = Field(default_factory=list)


class AgentCollectionOutput(BaseModel):
    """Records and isolated non-fatal errors produced by a collection agent."""

    records: list[RawLegalRecord] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    checkpoints: dict[str, dict[str, Any]] = Field(default_factory=dict)
    streamed_count: int = 0


class BaseCollectionAgent(ABC):
    """Abstract base class for domain collection agents."""

    name: str

    @abstractmethod
    async def collect(
        self,
        task: AgentTask,
        *,
        existing_checkpoints: dict[str, str] | None = None,
    ) -> AgentCollectionOutput:
        """Collect RawLegalRecord items for the given task without raising on isolated source errors."""
