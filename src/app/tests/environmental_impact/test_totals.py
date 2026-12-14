from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import sqlalchemy as sa
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncOptions,
)
from src.app.environmental_impact.domain.totals import ImpactQueryError
from src.app.environmental_impact.infra import totals_queries
from src.app.environmental_impact.infra.langsmith_reader import ImpactReadError
from src.app.environmental_impact.services.totals import get_account_impact_totals_sync
from src.app.tests.environmental_impact.test_synchronization import (
    NOW,
    SOURCE,
    USER,
    FixtureReader,
    model_run,
    rows,
    sync,
)


def totals(engine, *, user_id=USER, environment="test", as_of=NOW):
    return get_account_impact_totals_sync(
        engine, user_id, environment=environment, as_of=as_of
    )


def test_sums_decimal_ranges_and_metric_quality_independently(database_engine):
    first = model_run(error="model_error")
    second = model_run(
        metadata={
            **first.metadata,
            "ecologits": {
                "energy": {"value": Decimal("0.2"), "unit": "kWh"},
                "gwp": {"value": -1, "unit": "kgCO2eq"},
            },
        }
    )
    missing = model_run(metadata={**first.metadata, "ecologits": {}})
    failed = model_run(
        metadata={**first.metadata, "ecologits": {"error": "model_not_registered"}}
    )
    sync(database_engine, FixtureReader([first, second, missing, failed]))

    result = totals(database_engine)

    assert result.status == "recorded_usage"
    assert result.freshness == "fresh" and result.partial is True
    assert result.totals.observed_run_count == 4
    energy = result.totals.energy_kwh
    assert energy.bounds.minimum == Decimal(
        "0.20000000000000000000000000000000000000000000000001"
    )
    assert energy.bounds.maximum == Decimal(
        "0.20000000000000000000000000000000000000000000000002"
    )
    assert (
        energy.contributing_run_count,
        energy.missing_run_count,
        energy.error_run_count,
        energy.invalid_run_count,
        energy.unavailable_run_count,
    ) == (2, 1, 1, 0, 2)
    gwp = result.totals.gwp_kgco2e
    assert (
        gwp.contributing_run_count,
        gwp.missing_run_count,
        gwp.error_run_count,
        gwp.invalid_run_count,
    ) == (1, 1, 1, 1)
    assert gwp.bounds.minimum == gwp.bounds.maximum == Decimal("0.000001")
    water = result.totals.water_l
    assert water.bounds.minimum == water.bounds.maximum == 0
    assert water.contributing_run_count == 1
    assert water.unavailable_run_count == 3
    assert result.coverage.coverage_started_at == SOURCE.tracking_started_at
    assert result.coverage.processed_through == NOW - timedelta(minutes=2)
    assert result.coverage.last_success_at is not None
    assert result.sync_lag_seconds == 120
    assert result.has_unallocated_runs is False
    assert (
        '"minimum":"0.20000000000000000000000000000000000000000000000001"'
        in result.model_dump_json()
    )


def test_account_and_source_isolation_without_allocating_guest_or_unknown_activity(
    database_engine,
):
    account = model_run()
    other_user = uuid4()
    with database_engine.begin() as connection:
        connection.execute(
            sa.text("INSERT INTO user_related.inferred_user VALUES (:id)"),
            {"id": other_user},
        )
    other_account = model_run(
        metadata={**account.metadata, "welearn_user_id": str(other_user)}
    )
    guest = model_run(metadata={**account.metadata, "principal_kind": "guest"})
    unknown = model_run(metadata={**account.metadata, "welearn_user_id": str(uuid4())})
    unattributed_metadata = {**account.metadata, "principal_kind": "unattributed"}
    del unattributed_metadata["welearn_user_id"]
    unattributed = model_run(metadata=unattributed_metadata)
    invalid = model_run(metadata={**account.metadata, "principal_kind": "bad"})
    missing = model_run(metadata={"ls_provider": "mistral", "component": "chat_agent"})
    sync(
        database_engine,
        FixtureReader(
            [
                account,
                account,
                other_account,
                guest,
                unknown,
                unattributed,
                invalid,
                missing,
            ]
        ),
    )
    other_source = SOURCE.model_copy(
        update={"environment": "other", "project_id": uuid4()}
    )
    cross_source = model_run(project_id=other_source.project_id)
    sync(database_engine, FixtureReader([cross_source], source=other_source))

    result = totals(database_engine)

    assert result.totals.observed_run_count == 1
    assert result.totals.energy_kwh.bounds.minimum == Decimal("1e-50")
    assert result.has_unallocated_runs is True
    assert result.partial is False
    assert totals(database_engine, user_id=other_user).totals.observed_run_count == 1
    assert totals(database_engine, environment="other").has_unallocated_runs is False
    assert str(other_user) not in result.model_dump_json()
    assert str(account.trace_id) not in result.model_dump_json()


def test_uninitialized_and_never_successful_sources_are_not_zero_usage(database_engine):
    result = totals(database_engine)
    assert result.status == "unavailable"
    assert result.unavailable_reason == "source_not_initialized"
    assert result.totals is result.coverage is result.partial is None
    assert not rows(database_engine, "llm_impact_sync_state")
    with pytest.raises(ImpactSyncError, match="source_unavailable"):
        sync(
            database_engine,
            FixtureReader([model_run()], failure=ImpactReadError("source_unavailable")),
            options=SyncOptions(batch_size=1),
        )
    result = totals(database_engine)
    assert result.status == result.freshness == "unavailable"
    assert result.unavailable_reason == "sync_never_succeeded"
    assert result.totals is result.partial is result.has_unallocated_runs is None
    assert result.coverage.last_outcome == "failed"
    assert result.coverage.processed_through is None


def test_successful_empty_coverage_and_missing_metrics_are_distinct(database_engine):
    sync(database_engine, FixtureReader([]))
    empty = totals(database_engine)
    assert empty.status == "no_recorded_usage" and empty.freshness == "fresh"
    assert empty.totals.observed_run_count == 0 and empty.partial is False
    assert empty.totals.energy_kwh.bounds is None
    assert empty.totals.energy_kwh.unavailable_run_count == 0
    assert empty.totals.energy_kwh.contributing_run_count == 0
    missing = model_run(
        metadata={
            "ls_provider": "mistral",
            "component": "chat_agent",
            "principal_kind": "account",
            "welearn_user_id": str(USER),
        }
    )
    sync(database_engine, FixtureReader([missing]), as_of=NOW + timedelta(minutes=1))
    unknown = totals(database_engine)
    assert unknown.status == "recorded_usage"
    assert unknown.partial is True
    assert unknown.totals.energy_kwh.bounds is None
    assert unknown.totals.energy_kwh.unavailable_run_count == 1
    assert unknown.totals.energy_kwh.contributing_run_count == 0


@pytest.mark.parametrize(
    "lag,expected",
    [
        (timedelta(minutes=15), "fresh"),
        (timedelta(minutes=15, microseconds=1), "stale"),
        (timedelta(seconds=-1), "stale"),
    ],
)
def test_freshness_uses_exact_fifteen_minute_checkpoint_lag(
    database_engine, lag, expected
):
    sync(database_engine, FixtureReader([model_run()]))
    checkpoint = NOW - timedelta(minutes=2)
    result = totals(database_engine, as_of=checkpoint + lag)
    assert result.freshness == expected
    assert result.totals.observed_run_count == 1
    assert result.partial is False


def test_failed_attempt_retains_known_totals_and_excludes_partial_window_progress(
    database_engine,
):
    run = model_run()
    sync(database_engine, FixtureReader([run]))
    at_checkpoint = model_run(
        start_time=NOW - timedelta(minutes=2), end_time=NOW - timedelta(minutes=2)
    )
    with pytest.raises(ImpactSyncError, match="source_unavailable"):
        sync(
            database_engine,
            FixtureReader(
                [at_checkpoint], failure=ImpactReadError("source_unavailable")
            ),
            as_of=NOW + timedelta(minutes=1),
            options=SyncOptions(batch_size=1),
        )
    assert len(rows(database_engine)) == 2
    result = totals(database_engine)
    assert result.status == "recorded_usage" and result.freshness == "stale"
    assert result.totals.observed_run_count == 1
    assert result.coverage.failure_code == "source_unavailable"
    sync(
        database_engine,
        FixtureReader([at_checkpoint]),
        as_of=NOW + timedelta(minutes=1),
    )
    assert totals(database_engine).totals.observed_run_count == 2


def test_recent_reconciliation_cannot_hide_stale_incremental_coverage(database_engine):
    sync(database_engine, FixtureReader([model_run()]))
    sync(database_engine, FixtureReader([]), options=SyncOptions(reconcile_days=7))
    result = totals(database_engine, as_of=NOW + timedelta(hours=1))
    assert result.freshness == "stale"
    assert result.coverage.last_outcome == "succeeded"
    assert result.coverage.reconciled_through == result.coverage.processed_through
    assert result.totals.observed_run_count == 1


def test_corrections_and_retries_update_totals_without_double_counting(database_engine):
    run = model_run()
    sync(database_engine, FixtureReader([run]))
    corrected = run.model_copy(
        update={
            "metadata": {
                **run.metadata,
                "ecologits": {
                    **run.metadata["ecologits"],
                    "energy": {"value": Decimal("0.4"), "unit": "kWh"},
                },
            }
        }
    )
    retry = corrected.model_copy(update={"id": uuid4()})
    sync(
        database_engine,
        FixtureReader([corrected, corrected, retry]),
        as_of=NOW + timedelta(minutes=1),
    )
    result = totals(database_engine)
    assert result.totals.observed_run_count == 2
    assert (
        result.totals.energy_kwh.bounds.minimum
        == result.totals.energy_kwh.bounds.maximum
        == Decimal("0.8")
    )
    assert result.partial is False


def test_deleted_links_cannot_contribute_after_replay(database_engine):
    run = model_run()
    sync(database_engine, FixtureReader([run]))
    with database_engine.begin() as connection:
        connection.execute(
            sa.text("DELETE FROM user_related.inferred_user WHERE id=:id"), {"id": USER}
        )
        connection.execute(
            sa.text("INSERT INTO user_related.inferred_user VALUES (:id)"), {"id": USER}
        )
    sync(database_engine, FixtureReader([run]), as_of=NOW + timedelta(minutes=1))
    result = totals(database_engine)
    assert result.status == "no_recorded_usage"
    assert result.has_unallocated_runs is True
    assert result.totals.energy_kwh.bounds is None


def test_state_and_totals_use_one_read_only_snapshot_without_blocking_a_worker(
    database_engine,
):
    first = model_run()
    initial = sync(database_engine, FixtureReader([first]))
    advanced = False

    def after_cursor_execute(
        connection, cursor, statement, parameters, context, executemany
    ):
        nonlocal advanced
        if advanced or not statement.startswith("WITH impact_source AS"):
            return
        advanced = True
        assert (
            connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
            == "on"
        )
        sync(
            database_engine,
            FixtureReader([model_run()]),
            as_of=NOW + timedelta(minutes=1),
        )

    sa.event.listen(database_engine, "after_cursor_execute", after_cursor_execute)
    try:
        result = totals(database_engine)
    finally:
        sa.event.remove(database_engine, "after_cursor_execute", after_cursor_execute)
    assert advanced
    assert result.totals.observed_run_count == 1
    assert result.coverage.processed_through == initial.processed_through
    assert totals(database_engine).totals.observed_run_count == 2


def test_missing_schema_is_an_explicit_failure_not_no_usage(database_engine):
    with database_engine.begin() as connection:
        connection.execute(
            sa.text(
                "ALTER TABLE user_related.llm_impact_run RENAME COLUMN operation TO missing"
            )
        )
    with pytest.raises(ImpactQueryError, match="schema_unavailable"):
        totals(database_engine)
    assert not rows(database_engine, "llm_impact_sync_state")


def test_database_failure_is_bounded_and_not_a_success_shaped_zero():
    engine = MagicMock(spec=Engine)
    engine.dialect = MagicMock()
    engine.dialect.name = "postgresql"
    engine.connect.side_effect = OperationalError(
        "private query", {}, RuntimeError("private credentials")
    )
    with patch.object(totals_queries, "logger") as logger:
        with pytest.raises(ImpactQueryError, match="database_error"):
            totals(engine)
    logger.error.assert_called_once_with(
        "impact_totals_query_failed code=database_error"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"environment": "../private"},
        {"user_id": "not-a-uuid"},
        {"as_of": datetime(2026, 12, 14)},
    ],
)
def test_invalid_trusted_configuration_fails_before_database_access(kwargs):
    engine = MagicMock(spec=Engine)
    with pytest.raises(ImpactQueryError, match="invalid_configuration"):
        totals(engine, **kwargs)
    engine.connect.assert_not_called()
