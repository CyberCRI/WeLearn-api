import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.app.environmental_impact.domain.models import ImpactBounds
from src.app.environmental_impact.domain.responses import AccountImpactResponse
from src.app.environmental_impact.domain.totals import (
    AccountImpactResult,
    AccountImpactTotals,
    ImpactCoverage,
    MetricTotal,
)

NOW = datetime(2026, 12, 14, 12, tzinfo=UTC)
INTERNAL_FIELDS = {
    "unavailable_reason",
    "sync_lag_seconds",
    "has_unallocated_runs",
    "last_attempt_at",
    "last_outcome",
    "failure_code",
    "reconciled_from",
    "reconciled_through",
}


def coverage(*, initialized=True, freshness="stale"):
    lag = timedelta(minutes=20 if freshness == "stale" else 2)
    return ImpactCoverage(
        coverage_started_at=NOW - timedelta(days=7),
        processed_through=NOW - lag if initialized else None,
        last_success_at=NOW if initialized else None,
        last_attempt_at=NOW,
        last_outcome="failed" if freshness == "stale" else "succeeded",
        failure_code="source_unavailable" if freshness == "stale" else None,
        reconciled_from=NOW - timedelta(days=7) if initialized else None,
        reconciled_through=NOW - timedelta(minutes=20) if initialized else None,
    )


def metric(*, minimum="1e-50", maximum="2e-50", missing=0, error=0, invalid=0):
    return MetricTotal(
        bounds=ImpactBounds(minimum=Decimal(minimum), maximum=Decimal(maximum)),
        contributing_run_count=1,
        missing_run_count=missing,
        error_run_count=error,
        invalid_run_count=invalid,
    )


def result_for(metric_total, *, freshness="fresh"):
    totals = AccountImpactTotals(
        observed_run_count=(
            metric_total.contributing_run_count + metric_total.unavailable_run_count
        ),
        energy_kwh=metric_total,
        gwp_kgco2e=metric_total,
        water_l=metric_total,
    )
    return AccountImpactResult(
        status="recorded_usage" if totals.observed_run_count else "no_recorded_usage",
        coverage=coverage(freshness=freshness),
        totals=totals,
        freshness=freshness,
        sync_lag_seconds=1200 if freshness == "stale" else 120,
        has_unallocated_runs=True,
    )


@pytest.mark.parametrize("freshness", ["fresh", "stale"])
@pytest.mark.parametrize("partial", [False, True])
def test_projects_personal_counts_without_operational_or_global_details(
    freshness, partial
):
    result = result_for(
        metric(missing=int(partial), error=int(partial), invalid=int(partial)),
        freshness=freshness,
    )

    response = AccountImpactResponse.from_result(result)
    payload = json.loads(response.model_dump_json())

    assert set(payload) == {"status", "coverage", "totals", "freshness", "partial"}
    assert set(payload["coverage"]) == {
        "coverage_started_at",
        "processed_through",
        "last_success_at",
    }
    assert payload["coverage"]["processed_through"] == (
        "2026-12-14T11:40:00Z" if freshness == "stale" else "2026-12-14T11:58:00Z"
    )
    assert payload["coverage"]["last_success_at"] == "2026-12-14T12:00:00Z"
    assert payload["status"] == "recorded_usage"
    assert payload["freshness"] == freshness
    assert payload["partial"] is partial
    assert set(payload["totals"]) == {
        "observed_run_count",
        "energy_kwh",
        "gwp_kgco2e",
        "water_l",
    }
    assert payload["totals"]["observed_run_count"] == 1 + 3 * int(partial)
    for name in ("energy_kwh", "gwp_kgco2e", "water_l"):
        assert payload["totals"][name] == {
            "bounds": {"minimum": "1E-50", "maximum": "2E-50"},
            "contributing_run_count": 1,
            "missing_run_count": int(partial),
            "error_run_count": int(partial),
            "invalid_run_count": int(partial),
            "unavailable_run_count": 3 * int(partial),
        }
    assert all(
        f'"{field}"' not in response.model_dump_json() for field in INTERNAL_FIELDS
    )
    assert result.has_unallocated_runs is True
    assert result.coverage is not None
    assert result.coverage.failure_code == (
        "source_unavailable" if freshness == "stale" else None
    )


@pytest.mark.parametrize("source_exists", [False, True])
def test_unavailable_retains_nulls_and_only_safe_existing_coverage(source_exists):
    result = AccountImpactResult(
        status="unavailable",
        unavailable_reason=(
            "sync_never_succeeded" if source_exists else "source_not_initialized"
        ),
        coverage=coverage(initialized=False) if source_exists else None,
        totals=None,
        freshness="unavailable",
        sync_lag_seconds=None,
        has_unallocated_runs=None,
    )

    payload = AccountImpactResponse.from_result(result).model_dump(mode="json")

    assert payload == {
        "status": "unavailable",
        "coverage": (
            {
                "coverage_started_at": "2026-12-07T12:00:00Z",
                "processed_through": None,
                "last_success_at": None,
            }
            if source_exists
            else None
        ),
        "totals": None,
        "freshness": "unavailable",
        "partial": None,
    }


@pytest.mark.parametrize("kind", ["empty", "missing", "zero"])
def test_no_recorded_usage_missing_estimates_and_available_zero_stay_distinct(kind):
    if kind == "zero":
        metric_total = metric(minimum="0", maximum="0")
    else:
        metric_total = MetricTotal(
            bounds=None,
            contributing_run_count=0,
            missing_run_count=int(kind == "missing"),
            error_run_count=0,
            invalid_run_count=0,
        )

    payload = AccountImpactResponse.from_result(result_for(metric_total)).model_dump(
        mode="json"
    )

    assert payload["status"] == (
        "no_recorded_usage" if kind == "empty" else "recorded_usage"
    )
    assert payload["partial"] is (kind == "missing")
    assert payload["totals"]["observed_run_count"] == int(kind != "empty")
    for name in ("energy_kwh", "gwp_kgco2e", "water_l"):
        assert payload["totals"][name]["bounds"] == (
            {"minimum": "0", "maximum": "0"} if kind == "zero" else None
        )
        assert payload["totals"][name]["contributing_run_count"] == int(kind == "zero")
        assert payload["totals"][name]["unavailable_run_count"] == int(
            kind == "missing"
        )


def test_json_and_serialization_schema_preserve_exact_decimal_strings():
    minimum = "0.20000000000000000000000000000000000000000000000001"
    maximum = "0.20000000000000000000000000000000000000000000000002"
    response = AccountImpactResponse.from_result(
        result_for(metric(minimum=minimum, maximum=maximum))
    )
    payload = json.loads(response.model_dump_json())

    assert payload["totals"]["energy_kwh"]["bounds"] == {
        "minimum": minimum,
        "maximum": maximum,
    }
    schema = AccountImpactResponse.model_json_schema(mode="serialization")
    bounds = schema["$defs"]["ImpactBounds"]["properties"]
    assert bounds["minimum"]["type"] == bounds["maximum"]["type"] == "string"
    assert schema["required"] == [
        "status",
        "coverage",
        "totals",
        "freshness",
        "partial",
    ]
    assert all(f'"{field}"' not in json.dumps(schema) for field in INTERNAL_FIELDS)


def test_public_models_reject_internal_fields_instead_of_accepting_them_as_output():
    response = AccountImpactResponse.from_result(result_for(metric()))
    with pytest.raises(ValidationError, match="extra_forbidden"):
        AccountImpactResponse.model_validate(
            {
                **response.model_dump(mode="python", exclude={"totals"}),
                "totals": response.totals,
                "has_unallocated_runs": True,
            }
        )
    assert response.coverage is not None
    with pytest.raises(ValidationError, match="extra_forbidden"):
        response.coverage.model_validate(
            {
                **response.coverage.model_dump(),
                "failure_code": "source_unavailable",
            }
        )
