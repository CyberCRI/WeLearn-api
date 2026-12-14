from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from src.app.environmental_impact.domain.models import (
    DiagnosticCode,
    ImpactBounds,
    UTCDateTime,
)

RunCount = Annotated[int, Field(strict=True, ge=0)]
QueryErrorCode = Literal[
    "invalid_configuration",
    "schema_unavailable",
    "database_error",
    "invalid_persisted_data",
]


class ImpactQueryError(RuntimeError):
    def __init__(self, code: QueryErrorCode) -> None:
        self.code = code
        super().__init__(code)


class MetricTotal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bounds: ImpactBounds | None
    contributing_run_count: RunCount
    missing_run_count: RunCount
    error_run_count: RunCount
    invalid_run_count: RunCount

    @computed_field  # type: ignore[prop-decorator]
    @property
    def unavailable_run_count(self) -> int:
        return self.missing_run_count + self.error_run_count + self.invalid_run_count

    @model_validator(mode="after")
    def consistent_bounds(self) -> Self:
        if (self.bounds is not None) != (self.contributing_run_count > 0):
            raise ValueError("Bounds require contributing estimates")
        return self


class AccountImpactTotals(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_run_count: RunCount
    energy_kwh: MetricTotal
    gwp_kgco2e: MetricTotal
    water_l: MetricTotal

    @model_validator(mode="after")
    def consistent_counts(self) -> Self:
        for metric in (self.energy_kwh, self.gwp_kgco2e, self.water_l):
            if (
                metric.contributing_run_count + metric.unavailable_run_count
                != self.observed_run_count
            ):
                raise ValueError("Metric counts must cover all observed runs")
        return self


class ImpactCoverage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    coverage_started_at: UTCDateTime
    processed_through: UTCDateTime | None
    last_success_at: UTCDateTime | None
    last_attempt_at: UTCDateTime | None
    last_outcome: Literal["never", "running", "succeeded", "failed"]
    failure_code: DiagnosticCode | None
    reconciled_from: UTCDateTime | None
    reconciled_through: UTCDateTime | None


class ImpactTotalsSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    coverage: ImpactCoverage
    totals: AccountImpactTotals
    has_unallocated_runs: bool


class AccountImpactResult(BaseModel):
    """Internal result, not an authenticated HTTP response or ownership check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["unavailable", "no_recorded_usage", "recorded_usage"]
    unavailable_reason: (
        Literal["source_not_initialized", "sync_never_succeeded"] | None
    ) = None
    coverage: ImpactCoverage | None
    totals: AccountImpactTotals | None
    freshness: Literal["unavailable", "fresh", "stale"]
    sync_lag_seconds: float | None
    has_unallocated_runs: bool | None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def partial(self) -> bool | None:
        if self.totals is None:
            return None
        return any(
            metric.unavailable_run_count > 0
            for metric in (
                self.totals.energy_kwh,
                self.totals.gwp_kgco2e,
                self.totals.water_l,
            )
        )
