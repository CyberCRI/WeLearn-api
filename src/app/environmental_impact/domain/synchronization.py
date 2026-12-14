from datetime import timedelta
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.app.environmental_impact.domain.models import ImpactReadWindow, UTCDateTime


class ImpactSyncError(RuntimeError):
    """Only application-defined codes, never database or source exception text."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class SyncOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    settlement_delay: Annotated[timedelta, Field(ge=timedelta(0))] = timedelta(
        minutes=2
    )
    overlap: Annotated[timedelta, Field(ge=timedelta(0))] = timedelta(minutes=15)
    batch_size: Annotated[int, Field(strict=True, ge=1, le=1000)] = 500
    reconcile_days: Annotated[int, Field(strict=True, gt=0)] | None = None


class SyncCounts(BaseModel):
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    unlinked: int = 0


class SyncResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["completed", "no_work"]
    mode: Literal["incremental", "reconciliation"]
    window: ImpactReadWindow | None
    processed_through: UTCDateTime | None
    counts: SyncCounts


class SyncState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: UUID
    processed_through: UTCDateTime | None
