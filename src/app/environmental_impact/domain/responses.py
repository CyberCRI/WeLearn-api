"""Public account-impact contract; authentication belongs to the future route."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from src.app.environmental_impact.domain.models import UTCDateTime
from src.app.environmental_impact.domain.totals import (
    AccountImpactResult,
    AccountImpactTotals,
)


class ImpactCoverageResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    coverage_started_at: UTCDateTime = Field(
        description="Tracking start, not the account creation date."
    )
    processed_through: UTCDateTime | None = Field(
        description="Exclusive completion-time boundary of processed model runs."
    )
    last_success_at: UTCDateTime | None = Field(
        description=(
            "Last successful synchronization, which may be a reconciliation "
            "and does not replace processed_through."
        )
    )


class AccountImpactResponse(BaseModel):
    """Estimates for the authenticated account's recorded, eligible AI calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["unavailable", "no_recorded_usage", "recorded_usage"]
    coverage: ImpactCoverageResponse | None
    totals: AccountImpactTotals | None = Field(
        description=(
            "Account-only estimates in kWh, kgCO2eq and litres. Decimal bounds "
            "serialize as strings; null bounds mean no contributing estimates, "
            "not zero. Ranges are not statistical confidence intervals."
        )
    )
    freshness: Literal["unavailable", "fresh", "stale"]
    partial: bool | None = Field(
        description=(
            "Whether any recorded eligible run lacks any metric estimate. "
            "Null when totals are unavailable; false does not imply that all "
            "application activity was traced. Independent of freshness."
        )
    )

    @classmethod
    def from_result(cls, result: AccountImpactResult) -> Self:
        """Project approved fields only; this does not authorize the caller."""
        coverage = result.coverage
        return cls(
            status=result.status,
            coverage=(
                ImpactCoverageResponse(
                    coverage_started_at=coverage.coverage_started_at,
                    processed_through=coverage.processed_through,
                    last_success_at=coverage.last_success_at,
                )
                if coverage is not None
                else None
            ),
            totals=result.totals,
            freshness=result.freshness,
            partial=result.partial,
        )
