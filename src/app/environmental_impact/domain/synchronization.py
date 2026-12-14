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


class MetricSyncCounts(BaseModel):
    available: int = 0
    missing: int = 0
    error: int = 0
    invalid: int = 0


class SyncCounts(BaseModel):
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    unlinked: int = 0
    unattributed: int = 0
    missing_attribution: int = 0
    invalid_attribution: int = 0
    energy_kwh: MetricSyncCounts = Field(default_factory=MetricSyncCounts)
    gwp_kgco2e: MetricSyncCounts = Field(default_factory=MetricSyncCounts)
    water_l: MetricSyncCounts = Field(default_factory=MetricSyncCounts)

    def add_committed(self, batch: "SyncCounts") -> None:
        self.inserted += batch.inserted
        self.updated += batch.updated
        self.unchanged += batch.unchanged
        self.unlinked += batch.unlinked
        self.unattributed += batch.unattributed
        self.missing_attribution += batch.missing_attribution
        self.invalid_attribution += batch.invalid_attribution
        for current, incoming in (
            (self.energy_kwh, batch.energy_kwh),
            (self.gwp_kgco2e, batch.gwp_kgco2e),
            (self.water_l, batch.water_l),
        ):
            current.available += incoming.available
            current.missing += incoming.missing
            current.error += incoming.error
            current.invalid += incoming.invalid


class SyncResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["completed", "no_work"]
    mode: Literal["incremental", "reconciliation"]
    window: ImpactReadWindow | None
    processed_through: UTCDateTime | None
    counts: SyncCounts
    last_success_at: UTCDateTime | None = None


class SyncState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: UUID
    processed_through: UTCDateTime | None
    last_success_at: UTCDateTime | None = None
