"""SDK-independent records for importing environmental estimates."""

from datetime import UTC
from decimal import Decimal
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from src.app.shared.domain.impact_attribution import ImpactAttribution

UTCDateTime = Annotated[
    AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))
]
NonNegativeDecimal = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
DiagnosticCode = Annotated[
    str, StringConstraints(strict=True, pattern=r"^[a-z][a-z0-9_-]{0,63}$")
]
DiagnosticCodes = Annotated[tuple[DiagnosticCode, ...], Field(max_length=32)]
ImpactEnvironment = Annotated[
    str, StringConstraints(strict=True, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
]
Operation = Literal[
    "chat",
    "file_extraction",
    "syllabus",
    "syllabus_feedback",
    "read",
    "read_outline",
    "ideas",
    "selection",
    "adaptation",
    "verification",
]
AttributionStatus = Literal["valid", "missing", "invalid"]
MetricStatus = Literal["available", "missing", "error", "invalid"]
MetricIssue = Literal[
    "missing_ecologits",
    "invalid_ecologits",
    "missing_metric",
    "source_error",
    "invalid_metric",
    "unsupported_unit",
    "invalid_value",
    "invalid_range",
]
DiagnosticIssue = Literal["invalid_warnings", "invalid_errors", "invalid_error"]


class ImpactSource(BaseModel):
    """Trusted configuration supplied by the importer, never by trace metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project_id: UUID
    environment: ImpactEnvironment
    tracking_started_at: UTCDateTime


class ImpactRunInput(BaseModel):
    """Minimal projection supplied by a future LangSmith reader."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: UUID
    trace_id: UUID
    project_id: UUID
    run_type: str
    start_time: UTCDateTime
    end_time: UTCDateTime | None = None
    error: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class ImpactReadWindow(BaseModel):
    """Half-open completion-time window, supplied explicitly by the importer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    completed_from: UTCDateTime
    completed_before: UTCDateTime

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.completed_before <= self.completed_from:
            raise ValueError("Completion window must be nonempty and ordered")
        return self


class ImpactBounds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    minimum: NonNegativeDecimal
    maximum: NonNegativeDecimal

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("Impact bounds must be ordered")
        return self


class MetricEstimate(BaseModel):
    """Units are fixed by the containing field: kWh, kgCO2eq or litres."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: MetricStatus
    bounds: ImpactBounds | None = None
    issue: MetricIssue | None = None

    @model_validator(mode="after")
    def consistent_estimate(self) -> Self:
        if self.status == "available":
            if self.bounds is None or self.issue is not None:
                raise ValueError("Available estimates require bounds and no issue")
        elif self.bounds is not None or self.issue is None:
            raise ValueError("Unavailable estimates require an issue and no bounds")
        return self


class NormalizedImpactRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    normalization_version: Literal[1] = 1
    source: ImpactSource
    run_id: UUID
    trace_id: UUID
    started_at: UTCDateTime
    ended_at: UTCDateTime
    operation: Operation
    model_has_error: bool
    attribution_status: AttributionStatus
    attribution: ImpactAttribution | None
    energy_kwh: MetricEstimate
    gwp_kgco2e: MetricEstimate
    water_l: MetricEstimate
    warning_codes: DiagnosticCodes = ()
    error_codes: DiagnosticCodes = ()
    diagnostic_issues: tuple[DiagnosticIssue, ...] = ()

    @model_validator(mode="after")
    def consistent_run(self) -> Self:
        if (self.attribution_status == "valid") != (self.attribution is not None):
            raise ValueError("Only validated attribution may carry an identity")
        if self.started_at < self.source.tracking_started_at:
            raise ValueError("Run precedes the tracking period")
        if self.ended_at < self.started_at:
            raise ValueError("Run ends before it starts")
        return self
