import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
import sqlalchemy as sa

from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncOptions,
)
from src.app.environmental_impact.services import synchronization
from src.app.tests.environmental_impact.test_synchronization import (
    NOW,
    USER,
    FixtureReader,
    model_run,
    rows,
    sync,
)


def reports(engine):
    script = Path(__file__).resolve().parents[4] / "scripts/impact-sync-status.sql"
    statements = script.read_text().replace(":'environment'", ":environment").split(";")
    with engine.connect() as connection:
        return [
            connection.execute(sa.text(statement), {"environment": "test"})
            .mappings()
            .all()
            for statement in statements
            if statement.strip()
        ]


def test_job_observations_and_durable_quality_census_have_distinct_counts(
    database_engine,
):
    base = model_run()
    anonymous_metadata = {
        **base.metadata,
        "principal_kind": "unattributed",
        "ecologits": {"error": "model_not_registered"},
    }
    del anonymous_metadata["welearn_user_id"]
    anonymous = model_run(metadata=anonymous_metadata)
    missing = model_run(metadata={"ls_provider": "mistral", "component": "chat_agent"})
    invalid = model_run(
        metadata={
            **base.metadata,
            "principal_kind": "invalid",
            "ecologits": {"energy": {"value": 1, "unit": "unsupported"}},
        }
    )
    clock = datetime.now(UTC)
    runs = [
        run.model_copy(
            update={
                "start_time": clock - timedelta(minutes=4),
                "end_time": clock - timedelta(minutes=3),
            }
        )
        for run in (base, anonymous, missing, invalid)
    ]
    result = sync(database_engine, FixtureReader(runs), as_of=clock)
    counts = result.counts
    assert counts.fetched == counts.inserted == 4
    assert (
        counts.unattributed
        == counts.missing_attribution
        == counts.invalid_attribution
        == 1
    )
    assert counts.energy_kwh.model_dump() == {
        "available": 1,
        "missing": 1,
        "error": 1,
        "invalid": 1,
    }
    assert counts.gwp_kgco2e.model_dump() == {
        "available": 1,
        "missing": 2,
        "error": 1,
        "invalid": 0,
    }
    assert counts.water_l == counts.gwp_kgco2e
    assert (
        result.last_success_at
        == rows(database_engine, "llm_impact_sync_state")[0]["last_success_at"]
    )
    replay = sync(
        database_engine, FixtureReader(runs), as_of=clock + timedelta(seconds=1)
    )
    assert replay.counts.unchanged == 4
    assert replay.counts.inserted == 0
    health, quality = reports(database_engine)
    assert health[0]["freshness"] == "fresh"
    assert quality[0]["observed_runs"] == 4
    assert quality[0]["unattributed_runs"] == 1
    assert quality[0]["energy_error"] == quality[0]["energy_invalid"] == 1
    assert str(USER) not in json.dumps([dict(health[0]), dict(quality[0])], default=str)


def test_failed_batch_does_not_inflate_committed_quality_observations(database_engine):
    original = model_run()
    sync(database_engine, FixtureReader([original]))
    missing = model_run(metadata={"ls_provider": "mistral", "component": "chat_agent"})
    regressed = original.model_copy(
        update={"metadata": {**original.metadata, "ecologits": {}}}
    )
    with patch.object(synchronization, "logger") as logger:
        with pytest.raises(ImpactSyncError, match="estimate_regression"):
            sync(
                database_engine,
                FixtureReader([missing, model_run(id=uuid4()), regressed]),
                as_of=NOW + timedelta(minutes=1),
                options=SyncOptions(batch_size=2),
            )
    error = next(
        call
        for call in logger.error.call_args_list
        if call.args[0].startswith("impact_sync_failed")
    )
    committed = error.args[-1]
    assert committed["inserted"] == 2
    assert committed["energy_kwh"] == {
        "available": 1,
        "missing": 1,
        "error": 0,
        "invalid": 0,
    }
    assert committed["missing_attribution"] == 1
    assert committed["fetched"] == 3


def test_operations_report_never_treats_an_absent_or_failed_source_as_zero_success(
    database_engine,
):
    health, quality = reports(database_engine)
    assert health[0]["freshness"] == "source_not_initialized"
    assert health[0]["processed_through"] is None
    assert not quality
    from src.app.environmental_impact.infra.langsmith_reader import ImpactReadError

    with pytest.raises(ImpactSyncError, match="source_unavailable"):
        sync(
            database_engine,
            FixtureReader([], failure=ImpactReadError("source_unavailable")),
        )
    health, quality = reports(database_engine)
    assert health[0]["freshness"] == "unavailable"
    assert health[0]["last_outcome"] == "failed"
    assert health[0]["failure_code"] == "source_unavailable"
    assert not quality


def test_health_report_distinguishes_failed_progress_and_incomplete_reconciliation(
    database_engine,
):
    from src.app.environmental_impact.infra.langsmith_reader import ImpactReadError

    clock = datetime.now(UTC)
    initial = sync(database_engine, FixtureReader([]), as_of=clock)
    with pytest.raises(ImpactSyncError, match="source_unavailable"):
        sync(
            database_engine,
            FixtureReader([], failure=ImpactReadError("source_unavailable")),
            as_of=clock + timedelta(seconds=1),
        )
    health, _ = reports(database_engine)
    assert health[0]["freshness"] == "stale"
    assert health[0]["processed_through"] == initial.processed_through
    assert health[0]["last_success_at"] == initial.last_success_at
    sync(database_engine, FixtureReader([]), options=SyncOptions(reconcile_days=1))
    health, _ = reports(database_engine)
    assert health[0]["seven_day_reconciliation_complete"] is False
    sync(database_engine, FixtureReader([]), options=SyncOptions(reconcile_days=7))
    health, _ = reports(database_engine)
    assert health[0]["seven_day_reconciliation_complete"] is True
    assert health[0]["processed_through"] == initial.processed_through
