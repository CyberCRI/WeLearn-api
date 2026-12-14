"""Normalize scoped model runs without querying LangSmith or the database."""

from collections.abc import Mapping
from decimal import Decimal
from typing import Literal, NoReturn

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from src.app.environmental_impact.domain.models import (
    AttributionStatus,
    DiagnosticCode,
    DiagnosticCodes,
    DiagnosticIssue,
    ImpactBounds,
    ImpactRunInput,
    ImpactSource,
    MetricEstimate,
    MetricIssue,
    NormalizedImpactRun,
    Operation,
)
from src.app.shared.domain.impact_attribution import ImpactAttribution
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)

RejectionCode = Literal[
    "invalid_run",
    "project_mismatch",
    "not_model_run",
    "run_incomplete",
    "invalid_timestamps",
    "outside_tracking_period",
    "unsupported_provider",
    "unsupported_operation",
]
MetricName = Literal["energy", "gwp", "wcf"]
_PROMPTS: dict[str, Operation] = {
    "read": "read",
    "read_outline": "read_outline",
    "ideas": "ideas",
    "selection": "selection",
    "adaptation": "adaptation",
    "verification": "verification",
}
_SYLLABUS_AGENTS = {
    "SinglePassSyllabus",
    "UniversityTeacherAgent",
    "SDGExpertAgent",
    "PedagogicalEngineerAgent",
}


class ImpactRunRejectedError(ValueError):
    """A bounded rejection code, without source contents or validation inputs."""

    def __init__(self, code: RejectionCode) -> None:
        self.code = code
        super().__init__(code)


class _Diagnostic(BaseModel):
    model_config = ConfigDict(extra="ignore")

    code: DiagnosticCode


_diagnostics = TypeAdapter(list[_Diagnostic])
_codes = TypeAdapter(DiagnosticCodes)
_code = TypeAdapter(DiagnosticCode)


def _reject(code: RejectionCode) -> NoReturn:
    logger.warning("impact_run_rejected code=%s", code)
    raise ImpactRunRejectedError(code) from None


def _operation(metadata: Mapping[str, object]) -> Operation:
    component = metadata.get("component")
    if component == "chat_agent":
        return "chat"
    if component == "tutor_syllabus":
        agent = metadata.get("agent")
        if agent == "FeedbackAgent":
            return "syllabus_feedback"
        if isinstance(agent, str) and agent in _SYLLABUS_AGENTS:
            return "syllabus"
    if metadata.get("operation") == "extract_files_summaries":
        return "file_extraction"
    prompt = metadata.get("prompt")
    if isinstance(prompt, str) and prompt in _PROMPTS:
        return _PROMPTS[prompt]
    _reject("unsupported_operation")


def _attribution(
    metadata: Mapping[str, object],
) -> tuple[AttributionStatus, ImpactAttribution | None]:
    fields = {
        key: metadata[key]
        for key in ("principal_kind", "welearn_user_id")
        if key in metadata
    }
    if not fields:
        logger.warning("impact_run_attribution status=missing")
        return "missing", None
    try:
        # The trace contract requires an omitted ID, not a null field, here.
        if (
            fields.get("principal_kind") == "unattributed"
            and "welearn_user_id" in fields
        ):
            raise ValueError("Unattributed ID must be omitted")
        attribution = ImpactAttribution.model_validate(fields)
    except ValueError:
        logger.warning("impact_run_attribution status=invalid")
        return "invalid", None
    return "valid", attribution


def _diagnostic_codes(
    payload: Mapping[str, object],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[DiagnosticIssue, ...]]:
    issues: list[DiagnosticIssue] = []
    parsed: dict[str, tuple[str, ...]] = {}
    fields: tuple[tuple[str, DiagnosticIssue], ...] = (
        ("warnings", "invalid_warnings"),
        ("errors", "invalid_errors"),
    )
    for key, issue in fields:
        raw = payload.get(key)
        try:
            entries = _diagnostics.validate_python(raw) if raw is not None else []
            parsed[key] = _codes.validate_python(
                tuple(dict.fromkeys(entry.code for entry in entries))
            )
        except ValidationError:
            issues.append(issue)
            parsed[key] = ()
    if "error" in payload:
        try:
            code = _code.validate_python(payload["error"])
        except ValidationError:
            issues.append("invalid_error")
        else:
            parsed["errors"] = tuple(dict.fromkeys((*parsed["errors"], code)))
            if len(parsed["errors"]) > 32:
                issues.append("invalid_errors")
                parsed["errors"] = ()
    for issue in issues:
        logger.warning("impact_run_diagnostics issue=%s", issue)
    return parsed["warnings"], parsed["errors"], tuple(issues)


def _unavailable(
    name: MetricName,
    status: Literal["missing", "invalid", "error"],
    issue: MetricIssue,
) -> MetricEstimate:
    if status == "invalid":
        logger.warning("impact_run_metric_invalid metric=%s issue=%s", name, issue)
    return MetricEstimate(status=status, issue=issue)


def _number(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("Expected a numeric impact")
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError("Expected a finite nonnegative impact")
    return number


def _metric(
    payload: Mapping[str, object] | None,
    name: MetricName,
    unit: str,
    source_error: bool,
) -> MetricEstimate:
    if payload is None:
        return _unavailable(name, "missing", "missing_ecologits")
    if name not in payload or payload[name] is None:
        return _unavailable(
            name,
            "error" if source_error else "missing",
            "source_error" if source_error else "missing_metric",
        )
    metric = payload[name]
    if not isinstance(metric, dict):
        return _unavailable(name, "invalid", "invalid_metric")
    if metric.get("unit") != unit:
        return _unavailable(name, "invalid", "unsupported_unit")
    value = metric.get("value")
    if isinstance(value, dict):
        if set(value) != {"min", "max"}:
            return _unavailable(name, "invalid", "invalid_range")
        try:
            minimum, maximum = _number(value["min"]), _number(value["max"])
        except ValueError:
            return _unavailable(name, "invalid", "invalid_value")
        if minimum > maximum:
            return _unavailable(name, "invalid", "invalid_range")
    else:
        try:
            minimum = maximum = _number(value)
        except ValueError:
            return _unavailable(name, "invalid", "invalid_value")
    return MetricEstimate(
        status="available", bounds=ImpactBounds(minimum=minimum, maximum=maximum)
    )


def normalize_impact_run(
    run: ImpactRunInput | Mapping[str, object], *, source: ImpactSource
) -> NormalizedImpactRun:
    """Validate a reader projection; retain only allowlisted normalized facts."""
    try:
        candidate = ImpactRunInput.model_validate(run)
    except ValidationError:
        _reject("invalid_run")
    if candidate.project_id != source.project_id:
        _reject("project_mismatch")
    if candidate.run_type != "llm":
        _reject("not_model_run")
    if candidate.end_time is None:
        _reject("run_incomplete")
    if candidate.end_time < candidate.start_time:
        _reject("invalid_timestamps")
    if candidate.start_time < source.tracking_started_at:
        _reject("outside_tracking_period")
    metadata = candidate.metadata
    if metadata.get("ls_provider") != "mistral":
        _reject("unsupported_provider")
    operation = _operation(metadata)
    attribution_status, attribution = _attribution(metadata)

    payload = metadata.get("ecologits")
    warning_codes: tuple[str, ...] = ()
    error_codes: tuple[str, ...] = ()
    diagnostic_issues: tuple[DiagnosticIssue, ...] = ()
    if isinstance(payload, dict):
        warning_codes, error_codes, diagnostic_issues = _diagnostic_codes(payload)
        source_error = bool(payload.get("error") or payload.get("errors"))
        energy = _metric(payload, "energy", "kWh", source_error)
        gwp = _metric(payload, "gwp", "kgCO2eq", source_error)
        water = _metric(payload, "wcf", "L", source_error)
    elif "ecologits" not in metadata:
        energy = _metric(None, "energy", "kWh", False)
        gwp = _metric(None, "gwp", "kgCO2eq", False)
        water = _metric(None, "wcf", "L", False)
    else:
        energy = _unavailable("energy", "invalid", "invalid_ecologits")
        gwp = _unavailable("gwp", "invalid", "invalid_ecologits")
        water = _unavailable("wcf", "invalid", "invalid_ecologits")

    return NormalizedImpactRun(
        source=source,
        run_id=candidate.id,
        trace_id=candidate.trace_id,
        started_at=candidate.start_time,
        ended_at=candidate.end_time,
        operation=operation,
        model_has_error=bool(candidate.error),
        attribution_status=attribution_status,
        attribution=attribution,
        energy_kwh=energy,
        gwp_kgco2e=gwp,
        water_l=water,
        warning_codes=warning_codes,
        error_codes=error_codes,
        diagnostic_issues=diagnostic_issues,
    )
