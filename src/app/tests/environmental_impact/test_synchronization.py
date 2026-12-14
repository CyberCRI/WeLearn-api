import asyncio
import os
import threading
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import OperationalError

from src.app.environmental_impact.domain.models import (
    ImpactReadWindow,
    ImpactRunInput,
    ImpactSource,
)
from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncOptions,
)
from src.app.environmental_impact.infra.impact_store import ImpactStore
from src.app.environmental_impact.infra.langsmith_reader import ImpactReadError
from src.app.environmental_impact.services import synchronization
from src.app.environmental_impact.services.synchronization import synchronize_once

NOW = datetime(2026, 12, 14, 12, tzinfo=UTC)
SOURCE = ImpactSource(
    project_id=UUID("11111111-2222-4333-8444-555555555555"),
    environment="test",
    tracking_started_at=NOW - timedelta(days=30),
)
USER = UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
SCHEMA_SQL = Path(__file__).with_name("fixtures") / "impact_schema_1_7_0.sql"


@pytest.fixture
def database_engine():
    raw_url = os.getenv("WELEARN_TEST_POSTGRES_URL")
    if not raw_url:
        pytest.skip(
            "Set WELEARN_TEST_POSTGRES_URL to a disposable server with CREATEDB"
        )
    url = make_url(raw_url)
    admin = sa.create_engine(url, isolation_level="AUTOCOMMIT")
    name = f"welearn_impact_test_{uuid4().hex}"
    with admin.connect() as connection:
        connection.execute(sa.text(f'CREATE DATABASE "{name}"'))
    engine = sa.create_engine(url.set(database=name))
    try:
        with engine.begin() as connection:
            connection.execute(sa.text("CREATE SCHEMA user_related"))
            connection.execute(
                sa.text("CREATE TABLE user_related.inferred_user (id UUID PRIMARY KEY)")
            )
            for statement in SCHEMA_SQL.read_text().split(";"):
                if statement.strip():
                    connection.execute(sa.text(statement))
            connection.execute(
                sa.text("INSERT INTO user_related.inferred_user VALUES (:id)"),
                {"id": USER},
            )
        yield engine
    finally:
        engine.dispose()
        try:
            with admin.connect() as connection:
                connection.execute(sa.text(f'DROP DATABASE "{name}"'))
        finally:
            admin.dispose()


class FixtureReader:
    def __init__(
        self,
        runs: list[ImpactRunInput],
        *,
        failure: BaseException | None = None,
        source: ImpactSource = SOURCE,
    ):
        self.source = source
        self.endpoint = "https://eu.api.smith.langchain.com"
        self.runs = runs
        self.failure = failure
        self.windows: list[ImpactReadWindow] = []

    async def read_window(
        self, window: ImpactReadWindow
    ) -> AsyncIterator[ImpactRunInput]:
        self.windows.append(window)
        for run in self.runs:
            yield run
        if self.failure:
            raise self.failure


def model_run(*, metadata=None, **overrides) -> ImpactRunInput:
    return ImpactRunInput(
        **{
            "id": uuid4(),
            "trace_id": uuid4(),
            "project_id": SOURCE.project_id,
            "run_type": "llm",
            "start_time": NOW - timedelta(minutes=4),
            "end_time": NOW - timedelta(minutes=3),
            "metadata": (
                {
                    "ls_provider": "mistral",
                    "component": "chat_agent",
                    "principal_kind": "account",
                    "welearn_user_id": str(USER),
                    "ecologits": {
                        "energy": {
                            "value": {"min": Decimal("1e-50"), "max": Decimal("2e-50")},
                            "unit": "kWh",
                        },
                        "gwp": {"value": 0.000001, "unit": "kgCO2eq"},
                        "wcf": {"value": 0, "unit": "L"},
                    },
                }
                if metadata is None
                else metadata
            ),
            **overrides,
        }
    )


def sync(engine: Engine, reader: FixtureReader, *, as_of=NOW, **kwargs):
    return asyncio.run(synchronize_once(engine, reader, as_of=as_of, **kwargs))


def rows(engine: Engine, table="llm_impact_run"):
    assert table in ("llm_impact_run", "llm_impact_sync_state")
    with engine.connect() as connection:
        return (
            connection.execute(sa.text(f"SELECT * FROM user_related.{table}"))
            .mappings()
            .all()
        )


def test_replay_replaces_corrections_without_double_counting(database_engine):
    run = model_run()
    reader = FixtureReader([run, run, run.model_copy(update={"id": uuid4()})])
    initial = sync(database_engine, reader, options=SyncOptions(batch_size=1))
    assert (initial.counts.inserted, initial.counts.unchanged) == (2, 1)
    first = next(row for row in rows(database_engine) if row["run_id"] == run.id)
    assert first["energy_kwh_min"] == Decimal("1e-50")
    assert first["energy_kwh_max"] == Decimal("2e-50")
    assert first["water_l_min"] == first["water_l_max"] == 0
    assert first["inferred_user_id"] == USER
    assert reader.windows[0].completed_from == SOURCE.tracking_started_at
    assert reader.windows[0].completed_before == NOW - timedelta(minutes=2)

    changed = model_run(
        **run.model_dump(exclude={"metadata"}),
        metadata={
            **run.metadata,
            "ecologits": {
                "energy": {"value": 0.2, "unit": "kWh"},
                "gwp": {"value": 0.000001, "unit": "kgCO2eq"},
                "wcf": {"value": 0, "unit": "L"},
            },
        },
    )
    followup = FixtureReader([changed])
    result = sync(database_engine, followup, as_of=NOW + timedelta(minutes=1))
    assert (result.counts.updated, result.counts.inserted) == (1, 0)
    corrected = next(row for row in rows(database_engine) if row["run_id"] == run.id)
    assert len(rows(database_engine)) == 2
    assert corrected["energy_kwh_min"] == corrected["energy_kwh_max"] == Decimal("0.2")
    assert corrected["first_ingested_at"] == first["first_ingested_at"]
    assert corrected["last_ingested_at"] > first["last_ingested_at"]
    assert followup.windows[0].completed_from == initial.processed_through - timedelta(
        minutes=15
    )
    no_work = sync(database_engine, FixtureReader([]), as_of=NOW + timedelta(minutes=1))
    assert no_work.status == "no_work"


@pytest.mark.parametrize("initial_attribution", [{}, {"principal_kind": "wrong"}])
def test_missing_estimates_and_invalid_identity_can_be_repaired(
    database_engine, initial_attribution
):
    run = model_run(
        metadata={
            "ls_provider": "mistral",
            "component": "chat_agent",
            **initial_attribution,
        }
    )
    sync(database_engine, FixtureReader([run]))
    assert rows(database_engine)[0]["energy_kwh_status"] == "missing"
    corrected = model_run(**run.model_dump(exclude={"metadata"}))
    result = sync(
        database_engine, FixtureReader([corrected]), as_of=NOW + timedelta(minutes=1)
    )
    assert result.counts.updated == 1
    stored = rows(database_engine)[0]
    assert stored["inferred_user_id"] == USER
    assert stored["attribution_status"] == "valid"
    assert stored["energy_kwh_status"] == "available"


def test_partial_read_preserves_checkpoint_and_replays_committed_batches(
    database_engine,
):
    first, second = model_run(), model_run()
    sync(database_engine, FixtureReader([]), as_of=NOW - timedelta(minutes=1))
    before = rows(database_engine, "llm_impact_sync_state")[0]
    with pytest.raises(ImpactSyncError, match="source_unavailable"):
        sync(
            database_engine,
            FixtureReader([first], failure=ImpactReadError("source_unavailable")),
            options=SyncOptions(batch_size=1),
        )
    failed = rows(database_engine, "llm_impact_sync_state")[0]
    assert failed["processed_through"] == before["processed_through"]
    assert failed["last_success_at"] == before["last_success_at"]
    assert failed["last_outcome"] == "failed"
    assert failed["failure_code"] == "source_unavailable"
    assert len(rows(database_engine)) == 1
    replay = sync(
        database_engine,
        FixtureReader([first, second]),
        options=SyncOptions(batch_size=1),
    )
    assert (replay.counts.inserted, replay.counts.unchanged) == (1, 1)
    assert len(rows(database_engine)) == 2
    assert (
        rows(database_engine, "llm_impact_sync_state")[0]["last_outcome"] == "succeeded"
    )


@pytest.mark.parametrize(
    "change,code",
    [
        ({"principal_kind": "guest"}, "attribution_conflict"),
        ({"welearn_user_id": str(uuid4())}, "attribution_conflict"),
        ({"principal_kind": None}, "attribution_conflict"),
        ({"ecologits": {}}, "estimate_regression"),
        ({"component": "unknown"}, "run_conflict"),
    ],
)
def test_regressions_fail_window_and_roll_back_entire_batch(
    database_engine, change, code
):
    original = model_run(id=UUID(int=100))
    sync(database_engine, FixtureReader([original]))
    before = dict(rows(database_engine)[0])
    checkpoint = rows(database_engine, "llm_impact_sync_state")[0]["processed_through"]
    conflicting = original.model_copy(
        update={"metadata": {**original.metadata, **change}}
    )
    new = model_run(id=UUID(int=1))
    with pytest.raises(ImpactSyncError, match=code):
        sync(
            database_engine,
            FixtureReader([new, conflicting]),
            as_of=NOW + timedelta(minutes=1),
        )
    assert rows(database_engine) == [before]
    assert (
        rows(database_engine, "llm_impact_sync_state")[0]["processed_through"]
        == checkpoint
    )


def test_deleted_and_previously_unknown_users_are_never_relinked(database_engine):
    unknown_id = uuid4()
    known, unknown = model_run(), model_run()
    unknown = unknown.model_copy(
        update={"metadata": {**unknown.metadata, "welearn_user_id": str(unknown_id)}}
    )
    first = sync(database_engine, FixtureReader([known, unknown]))
    assert first.counts.unlinked == 1
    with database_engine.begin() as connection:
        connection.execute(
            sa.text("DELETE FROM user_related.inferred_user WHERE id=:id"), {"id": USER}
        )
        connection.execute(
            sa.text("INSERT INTO user_related.inferred_user VALUES (:a), (:b)"),
            {"a": USER, "b": unknown_id},
        )
    assert all(row["inferred_user_id"] is None for row in rows(database_engine))
    result = sync(
        database_engine,
        FixtureReader([known, unknown]),
        as_of=NOW + timedelta(minutes=1),
    )
    assert result.counts.unlinked == 2
    assert result.counts.unchanged == 2
    assert all(row["inferred_user_id"] is None for row in rows(database_engine))
    assert all(
        row["energy_kwh_min"] == Decimal("1e-50") for row in rows(database_engine)
    )


def test_account_guest_and_unattributed_keep_their_own_classification(database_engine):
    account = model_run()
    guest = model_run(metadata={**account.metadata, "principal_kind": "guest"})
    unattributed_metadata = {**account.metadata, "principal_kind": "unattributed"}
    del unattributed_metadata["welearn_user_id"]
    unattributed = model_run(metadata=unattributed_metadata)
    sync(database_engine, FixtureReader([account, guest, unattributed]))
    stored = {row["principal_kind"]: row for row in rows(database_engine)}
    assert stored["account"]["inferred_user_id"] == USER
    assert stored["guest"]["inferred_user_id"] == USER
    assert stored["unattributed"]["inferred_user_id"] is None


def test_user_key_share_prevents_deletion_between_lookup_and_insert(database_engine):
    checked = False

    def after_cursor_execute(
        connection, cursor, statement, parameters, context, executemany
    ):
        nonlocal checked
        if checked or "FOR KEY SHARE" not in statement:
            return
        checked = True

        def delete_user():
            with database_engine.begin() as deleting:
                deleting.execute(sa.text("SET LOCAL lock_timeout = '100ms'"))
                deleting.execute(
                    sa.text("DELETE FROM user_related.inferred_user WHERE id=:id"),
                    {"id": USER},
                )

        with ThreadPoolExecutor(max_workers=1) as executor:
            with pytest.raises(OperationalError) as error:
                executor.submit(delete_user).result(timeout=5)
        assert error.value.orig.sqlstate == "55P03"

    sa.event.listen(database_engine, "after_cursor_execute", after_cursor_execute)
    try:
        sync(database_engine, FixtureReader([model_run()]))
    finally:
        sa.event.remove(database_engine, "after_cursor_execute", after_cursor_execute)
    assert checked
    assert rows(database_engine)[0]["inferred_user_id"] == USER


def test_source_lock_is_exclusive_without_an_open_network_wait_transaction(
    database_engine,
):
    class LockCheckingReader(FixtureReader):
        async def read_window(self, window):
            before = dict(rows(database_engine, "llm_impact_sync_state")[0])
            with pytest.raises(ImpactSyncError, match="source_locked"):
                await synchronize_once(database_engine, FixtureReader([]), as_of=NOW)
            assert rows(database_engine, "llm_impact_sync_state") == [before]
            with database_engine.connect() as observer:
                assert (
                    observer.scalar(
                        sa.text(
                            "SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() "
                            "AND state = 'idle in transaction'"
                        )
                    )
                    == 0
                )
            other = SOURCE.model_copy(
                update={"project_id": uuid4(), "environment": "other"}
            )
            independent = await synchronize_once(
                database_engine, FixtureReader([], source=other), as_of=NOW
            )
            assert independent.status == "completed"
            async for run in super().read_window(window):
                yield run

    sync(database_engine, LockCheckingReader([model_run()]))
    assert len(rows(database_engine, "llm_impact_sync_state")) == 2


def test_cancellation_releases_lock_and_leaves_prior_batches_replayable(
    database_engine,
):
    run = model_run()
    with pytest.raises(asyncio.CancelledError):
        sync(
            database_engine,
            FixtureReader([run], failure=asyncio.CancelledError()),
            options=SyncOptions(batch_size=1),
        )
    state = rows(database_engine, "llm_impact_sync_state")[0]
    assert state["failure_code"] == "cancelled"
    assert state["processed_through"] is state["last_success_at"] is None
    result = sync(database_engine, FixtureReader([run]))
    assert result.counts.unchanged == 1


def test_reconciliation_finds_late_runs_without_advancing_incremental_checkpoint(
    database_engine,
):
    initial = sync(database_engine, FixtureReader([]))
    late = model_run(
        start_time=NOW - timedelta(days=3, seconds=1), end_time=NOW - timedelta(days=3)
    )
    reader = FixtureReader([late])
    result = sync(database_engine, reader, options=SyncOptions(reconcile_days=7))
    assert result.mode == "reconciliation"
    assert result.processed_through == initial.processed_through
    assert reader.windows[0].completed_from == initial.processed_through - timedelta(
        days=7
    )
    before = dict(rows(database_engine, "llm_impact_sync_state")[0])
    assert before["reconciled_through"] == initial.processed_through
    assert before["reconciled_from"] == reader.windows[0].completed_from
    with pytest.raises(ImpactSyncError, match="source_unavailable"):
        sync(
            database_engine,
            FixtureReader([], failure=ImpactReadError("source_unavailable")),
            reconciliation=ImpactReadWindow(
                completed_from=SOURCE.tracking_started_at,
                completed_before=initial.processed_through,
            ),
        )
    failed = rows(database_engine, "llm_impact_sync_state")[0]
    for field in (
        "processed_through",
        "last_success_at",
        "reconciled_from",
        "reconciled_through",
    ):
        assert failed[field] == before[field]
    assert len(rows(database_engine)) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("project_id", uuid4()),
        ("tracking_started_at", SOURCE.tracking_started_at + timedelta(seconds=1)),
    ],
)
def test_source_configuration_cannot_be_relabelled(database_engine, field, value):
    sync(database_engine, FixtureReader([]))
    before = dict(rows(database_engine, "llm_impact_sync_state")[0])
    with pytest.raises(ImpactSyncError, match="source_configuration_mismatch"):
        sync(
            database_engine,
            FixtureReader([], source=SOURCE.model_copy(update={field: value})),
        )
    assert rows(database_engine, "llm_impact_sync_state") == [before]


def test_same_run_id_cannot_cross_sources(database_engine):
    run = model_run()
    sync(database_engine, FixtureReader([run]))
    original = dict(rows(database_engine)[0])
    other = SOURCE.model_copy(update={"project_id": uuid4(), "environment": "other"})
    with pytest.raises(ImpactSyncError, match="run_conflict"):
        sync(
            database_engine,
            FixtureReader(
                [run.model_copy(update={"project_id": other.project_id})], source=other
            ),
        )
    assert rows(database_engine) == [original]


def test_exclusions_are_counted_but_malformed_runs_fail_the_window(database_engine):
    unsupported = model_run(metadata={"ls_provider": "other"})
    result = sync(database_engine, FixtureReader([unsupported]))
    assert result.counts.rejected == result.counts.fetched == 1
    assert not rows(database_engine)
    incomplete = model_run(end_time=None)
    with pytest.raises(ImpactSyncError, match="normalization_failed"):
        sync(
            database_engine,
            FixtureReader([incomplete]),
            as_of=NOW + timedelta(minutes=1),
        )


def test_empty_window_records_progress_but_no_work_does_not_refresh_success(
    database_engine,
):
    first = sync(database_engine, FixtureReader([]))
    assert first.status == "completed" and first.counts.fetched == 0
    before = dict(rows(database_engine, "llm_impact_sync_state")[0])
    reader = FixtureReader([])
    assert sync(database_engine, reader).status == "no_work"
    assert not reader.windows
    assert rows(database_engine, "llm_impact_sync_state") == [before]
    with pytest.raises(ImpactSyncError, match="invalid_window"):
        sync(database_engine, reader, as_of=NOW - timedelta(minutes=1))


def test_database_failure_does_not_advance_checkpoint(database_engine):
    with patch.object(
        ImpactStore,
        "write_batch",
        side_effect=OperationalError(
            "private query", {}, RuntimeError("private database details")
        ),
    ):
        with pytest.raises(ImpactSyncError, match="database_error"):
            sync(database_engine, FixtureReader([model_run()]))
    state = rows(database_engine, "llm_impact_sync_state")[0]
    assert state["failure_code"] == "database_error"
    assert state["processed_through"] is None
    assert not rows(database_engine)


def test_failure_state_write_failure_is_explicit_and_never_successful(database_engine):
    with patch.object(
        ImpactStore, "fail", side_effect=OperationalError("private", {}, Exception())
    ):
        with patch.object(synchronization, "logger") as logger:
            with pytest.raises(ImpactSyncError, match="source_unavailable"):
                sync(
                    database_engine,
                    FixtureReader([], failure=ImpactReadError("source_unavailable")),
                )
    logger.error.assert_any_call(
        "impact_sync_failure_state_unavailable code=database_error"
    )
    state = rows(database_engine, "llm_impact_sync_state")[0]
    assert state["last_outcome"] == "running"
    assert state["processed_through"] is None
    assert sync(database_engine, FixtureReader([])).status == "completed"


def test_initial_connection_failure_has_a_bounded_service_error():
    engine = MagicMock(spec=Engine)
    engine.dialect = MagicMock(name="postgresql")
    engine.dialect.name = "postgresql"
    engine.connect.side_effect = OperationalError(
        "private database details", {}, RuntimeError("private credentials")
    )
    with pytest.raises(ImpactSyncError, match="database_error"):
        sync(engine, FixtureReader([]))


def test_batch_rollback_is_preserved_with_an_autocommit_engine(database_engine):
    engine = database_engine.execution_options(isolation_level="AUTOCOMMIT")
    original = model_run(id=UUID(int=100))
    sync(engine, FixtureReader([original]))
    before = dict(rows(database_engine)[0])
    regressed = original.model_copy(
        update={"metadata": {**original.metadata, "ecologits": {}}}
    )
    with pytest.raises(ImpactSyncError, match="estimate_regression"):
        sync(
            engine,
            FixtureReader([model_run(id=UUID(int=1)), regressed]),
            as_of=NOW + timedelta(minutes=1),
        )
    assert rows(database_engine) == [before]


def test_concurrent_sources_cannot_claim_the_same_model_run(database_engine):
    barrier = threading.Barrier(2)
    thread_state = threading.local()

    def synchronize_selection(
        connection, cursor, statement, parameters, context, executemany
    ):
        if (
            "llm_impact_run" in statement
            and "FOR UPDATE" in statement
            and not getattr(thread_state, "waited", False)
        ):
            thread_state.waited = True
            barrier.wait(timeout=10)

    first = model_run()
    other_source = SOURCE.model_copy(
        update={"environment": "other", "project_id": uuid4()}
    )
    second = first.model_copy(update={"project_id": other_source.project_id})
    sa.event.listen(database_engine, "after_cursor_execute", synchronize_selection)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(sync, database_engine, FixtureReader([first])),
                executor.submit(
                    sync, database_engine, FixtureReader([second], source=other_source)
                ),
            ]
            results = []
            for future in futures:
                try:
                    results.append(future.result(timeout=20).status)
                except ImpactSyncError as error:
                    results.append(error.code)
    finally:
        sa.event.remove(database_engine, "after_cursor_execute", synchronize_selection)
    assert sorted(results) == ["completed", "run_conflict"]
    assert len(rows(database_engine)) == 1
    states = rows(database_engine, "llm_impact_sync_state")
    assert sorted(state["last_outcome"] for state in states) == ["failed", "succeeded"]


def test_unlock_failure_invalidates_the_connection_instead_of_pooling_a_lock(
    database_engine,
):
    def fail_unlock(connection, cursor, statement, parameters, context, executemany):
        if "pg_advisory_unlock" in statement:
            raise OperationalError("private query", {}, RuntimeError("unlock failed"))

    sa.event.listen(database_engine, "before_cursor_execute", fail_unlock)
    try:
        with pytest.raises(ImpactSyncError, match="lock_release_failed"):
            sync(database_engine, FixtureReader([]))
    finally:
        sa.event.remove(database_engine, "before_cursor_execute", fail_unlock)
    assert (
        sync(
            database_engine, FixtureReader([]), as_of=NOW + timedelta(minutes=1)
        ).status
        == "completed"
    )


def test_window_bounds_clamp_overlap_and_reconciliation_to_coverage():
    early_checkpoint = SOURCE.tracking_started_at + timedelta(minutes=3)
    window = synchronization._read_window(
        SOURCE,
        early_checkpoint,
        SOURCE.tracking_started_at + timedelta(minutes=8),
        SyncOptions(overlap=timedelta.max),
        None,
    )
    assert window.completed_from == SOURCE.tracking_started_at
    assert window.completed_before == SOURCE.tracking_started_at + timedelta(minutes=6)
    reconciled = synchronization._read_window(
        SOURCE,
        NOW,
        NOW,
        SyncOptions(reconcile_days=10**12),
        None,
    )
    assert reconciled.completed_from == SOURCE.tracking_started_at
    assert reconciled.completed_before == NOW


@pytest.mark.parametrize(
    "before,after",
    [(timedelta(seconds=-1), timedelta(0)), (timedelta(0), timedelta(seconds=1))],
)
def test_reconciliation_rejects_intervals_outside_committed_coverage(before, after):
    with pytest.raises(ImpactSyncError, match="invalid_window"):
        synchronization._read_window(
            SOURCE,
            NOW,
            NOW,
            SyncOptions(),
            ImpactReadWindow(
                completed_from=SOURCE.tracking_started_at + before,
                completed_before=NOW + after,
            ),
        )


def test_reconciliation_requires_an_existing_checkpoint():
    with pytest.raises(ImpactSyncError, match="reconciliation_before_sync"):
        synchronization._read_window(
            SOURCE, None, NOW, SyncOptions(reconcile_days=7), None
        )


def test_missing_schema_fails_before_read_and_releases_lock(database_engine):
    with database_engine.begin() as connection:
        connection.execute(
            sa.text(
                "ALTER TABLE user_related.llm_impact_run RENAME COLUMN operation TO missing"
            )
        )
    reader = FixtureReader([])
    for _ in range(2):
        with pytest.raises(ImpactSyncError, match="schema_unavailable"):
            sync(database_engine, reader)
    assert not reader.windows
    assert not rows(database_engine, "llm_impact_sync_state")


def test_lost_connection_cannot_reconnect_to_record_failure_without_lock(
    database_engine,
):
    def disconnect(store, batch):
        store.connection.invalidate()
        raise OperationalError("private query", {}, RuntimeError("connection lost"))

    with patch.object(ImpactStore, "write_batch", disconnect):
        with patch.object(synchronization, "logger") as logger:
            with pytest.raises(ImpactSyncError, match="database_error"):
                sync(database_engine, FixtureReader([model_run()]))
    logger.error.assert_any_call(
        "impact_sync_failure_state_unavailable code=database_error"
    )
    state = rows(database_engine, "llm_impact_sync_state")[0]
    assert state["last_outcome"] == "running"
    assert state["processed_through"] is None
    assert sync(database_engine, FixtureReader([])).status == "completed"
