"""Short PostgreSQL transactions under a connection-owned advisory lock."""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine, RowMapping
from sqlalchemy.exc import NoSuchTableError, SQLAlchemyError

from src.app.environmental_impact.domain.models import (
    ImpactReadWindow,
    ImpactSource,
    NormalizedImpactRun,
)
from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncCounts,
    SyncState,
)
from src.app.environmental_impact.infra.impact_tables import (
    METRICS,
    ImpactSchemaUnavailableError,
    reflect_impact_tables,
)

_LOCK_NAMESPACE = 0x574C494D


def _record_quality(run: NormalizedImpactRun, counts: SyncCounts) -> None:
    if run.attribution_status == "missing":
        counts.missing_attribution += 1
    elif run.attribution_status == "invalid":
        counts.invalid_attribution += 1
    elif (
        run.attribution is not None and run.attribution.principal_kind == "unattributed"
    ):
        counts.unattributed += 1
    for estimate, quality in (
        (run.energy_kwh, counts.energy_kwh),
        (run.gwp_kgco2e, counts.gwp_kgco2e),
        (run.water_l, counts.water_l),
    ):
        if estimate.status == "available":
            quality.available += 1
        elif estimate.status == "missing":
            quality.missing += 1
        elif estimate.status == "error":
            quality.error += 1
        else:
            quality.invalid += 1


class ImpactStore:
    def __init__(self, connection: Connection, source: ImpactSource, endpoint: str):
        self.connection = connection
        self.source = source
        try:
            self.states, self.runs = reflect_impact_tables(connection)
            self.users = sa.Table(
                "inferred_user",
                self.states.metadata,
                schema="user_related",
                autoload_with=connection,
                resolve_fks=False,
            )
        except (ImpactSchemaUnavailableError, NoSuchTableError):
            raise ImpactSyncError("schema_unavailable") from None
        if "id" not in self.users.c:
            raise ImpactSyncError("schema_unavailable")
        connection.commit()
        with connection.begin():
            connection.execute(
                insert(self.states)
                .values(
                    id=uuid4(),
                    environment=source.environment,
                    project_id=source.project_id,
                    source_endpoint=endpoint,
                    coverage_started_at=source.tracking_started_at,
                )
                .on_conflict_do_nothing()
            )
            row = (
                connection.execute(
                    sa.select(self.states).where(
                        self.states.c.environment == source.environment
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None or (
                row["project_id"] != source.project_id
                or row["source_endpoint"] != endpoint
                or row["coverage_started_at"] != source.tracking_started_at
            ):
                raise ImpactSyncError("source_configuration_mismatch")
            self.state = SyncState.model_validate(
                {
                    "source_id": row["id"],
                    "processed_through": row["processed_through"],
                    "last_success_at": row["last_success_at"],
                }
            )

    def start(self) -> None:
        with self.connection.begin():
            self.connection.execute(
                self.states.update()
                .where(self.states.c.id == self.state.source_id)
                .values(
                    last_attempt_at=sa.func.clock_timestamp(),
                    last_outcome="running",
                    failure_code=None,
                )
            )

    def fail(self, code: str) -> None:
        if self.connection.invalidated or self.connection.closed:
            # Reconnecting would write state without owning the source lock.
            raise ImpactSyncError("lock_connection_lost")
        self.connection.rollback()
        with self.connection.begin():
            self.connection.execute(
                self.states.update()
                .where(self.states.c.id == self.state.source_id)
                .values(
                    last_outcome="failed",
                    failure_code=code,
                )
            )

    def succeed(self, window: ImpactReadWindow, *, reconciliation: bool) -> None:
        values: dict[str, object] = {
            "last_outcome": "succeeded",
            "failure_code": None,
            "last_success_at": sa.func.clock_timestamp(),
        }
        if reconciliation:
            values.update(
                reconciled_from=window.completed_from,
                reconciled_through=window.completed_before,
            )
        else:
            values["processed_through"] = window.completed_before
        with self.connection.begin():
            row = (
                self.connection.execute(
                    self.states.update()
                    .where(self.states.c.id == self.state.source_id)
                    .values(**values)
                    .returning(
                        self.states.c.processed_through, self.states.c.last_success_at
                    )
                )
                .mappings()
                .one()
            )
        self.state = SyncState(
            source_id=self.state.source_id,
            processed_through=row["processed_through"],
            last_success_at=row["last_success_at"],
        )

    def knows_run(self, run_id: UUID) -> bool:
        with self.connection.begin():
            return (
                self.connection.scalar(
                    sa.select(self.runs.c.run_id).where(self.runs.c.run_id == run_id)
                )
                is not None
            )

    def _values(self, run: NormalizedImpactRun, users: set[UUID]) -> dict[str, object]:
        if run.source != self.source:
            raise ImpactSyncError("run_conflict")
        attribution = run.attribution
        user_id = attribution.welearn_user_id if attribution is not None else None
        values: dict[str, object] = {
            "run_id": run.run_id,
            "source_id": self.state.source_id,
            "trace_id": run.trace_id,
            "operation": run.operation,
            "principal_kind": attribution.principal_kind if attribution else None,
            "inferred_user_id": user_id if user_id in users else None,
            "attribution_status": run.attribution_status,
            "started_at": run.started_at,
            "ended_at": run.ended_at,
            "model_has_error": run.model_has_error,
            "normalization_version": run.normalization_version,
            "warning_codes": list(run.warning_codes),
            "error_codes": list(run.error_codes),
            "diagnostic_issues": list(run.diagnostic_issues),
        }
        for metric in METRICS:
            estimate = getattr(run, metric)
            values.update(
                {
                    f"{metric}_status": estimate.status,
                    f"{metric}_issue": estimate.issue,
                    f"{metric}_min": (
                        estimate.bounds.minimum if estimate.bounds else None
                    ),
                    f"{metric}_max": (
                        estimate.bounds.maximum if estimate.bounds else None
                    ),
                }
            )
        return values

    def _merge(
        self,
        old: RowMapping,
        values: dict[str, object],
        run: NormalizedImpactRun,
    ) -> None:
        if any(
            old[key] != values[key]
            for key in ("source_id", "trace_id", "started_at", "operation")
        ):
            raise ImpactSyncError("run_conflict")
        version = old["normalization_version"]
        if not isinstance(version, int) or version > run.normalization_version:
            raise ImpactSyncError("run_conflict")
        if old["attribution_status"] == "valid":
            if (
                run.attribution_status != "valid"
                or old["principal_kind"] != values["principal_kind"]
                or (
                    old["inferred_user_id"] is not None
                    and (
                        run.attribution is None
                        or old["inferred_user_id"] != run.attribution.welearn_user_id
                    )
                )
            ):
                raise ImpactSyncError("attribution_conflict")
            # A null link may have been cleared by deletion. Never restore it.
            if old["inferred_user_id"] is None:
                values["inferred_user_id"] = None
        for metric in METRICS:
            if (
                old[f"{metric}_status"] == "available"
                and values[f"{metric}_status"] != "available"
            ):
                raise ImpactSyncError("estimate_regression")

    def write_batch(self, batch: list[NormalizedImpactRun]) -> SyncCounts:
        counts = SyncCounts()
        user_ids = {
            run.attribution.welearn_user_id
            for run in batch
            if run.attribution is not None
            and run.attribution.welearn_user_id is not None
        }
        with self.connection.begin():
            # Lock users before ledger rows, so deletion cannot race a new FK link.
            users = set(
                self.connection.execute(
                    sa.select(self.users.c.id)
                    .where(self.users.c.id.in_(user_ids))
                    .order_by(self.users.c.id)
                    .with_for_update(read=True, key_share=True)
                ).scalars()
            )
            for run in sorted(batch, key=lambda item: item.run_id):
                values = self._values(run, users)
                old = (
                    self.connection.execute(
                        sa.select(self.runs)
                        .where(self.runs.c.run_id == run.run_id)
                        .with_for_update()
                    )
                    .mappings()
                    .one_or_none()
                )
                if old is None:
                    inserted = self.connection.scalar(
                        insert(self.runs)
                        .values(**values)
                        .on_conflict_do_nothing(index_elements=["run_id"])
                        .returning(self.runs.c.run_id)
                    )
                    if inserted is not None:
                        counts.inserted += 1
                    else:
                        old = (
                            self.connection.execute(
                                sa.select(self.runs)
                                .where(self.runs.c.run_id == run.run_id)
                                .with_for_update()
                            )
                            .mappings()
                            .one()
                        )
                if old is not None:
                    self._merge(old, values, run)
                    changed = any(old[key] != value for key, value in values.items())
                    self.connection.execute(
                        self.runs.update()
                        .where(self.runs.c.run_id == run.run_id)
                        .values(
                            **{
                                key: value
                                for key, value in values.items()
                                if key != "run_id"
                            },
                            last_ingested_at=sa.func.now(),
                        )
                    )
                    if changed:
                        counts.updated += 1
                    else:
                        counts.unchanged += 1
                if (
                    values["principal_kind"] in ("account", "guest")
                    and values["inferred_user_id"] is None
                ):
                    counts.unlinked += 1
                _record_quality(run, counts)
        return counts


@contextmanager
def locked_impact_store(
    engine: Engine, *, source: ImpactSource, endpoint: str
) -> Iterator[ImpactStore]:
    if engine.dialect.name != "postgresql":
        raise ImpactSyncError("invalid_configuration")
    key = int.from_bytes(
        hashlib.sha256(source.environment.encode("ascii")).digest()[:4], signed=True
    )
    try:
        with engine.connect() as connection:
            connection.execution_options(isolation_level="READ COMMITTED")
            acquired = False
            try:
                acquired = bool(
                    connection.scalar(
                        sa.select(sa.func.pg_try_advisory_lock(_LOCK_NAMESPACE, key))
                    )
                )
                connection.commit()
                if not acquired:
                    raise ImpactSyncError("source_locked")
                yield ImpactStore(connection, source, endpoint)
            finally:
                if acquired and not connection.invalidated:
                    try:
                        connection.rollback()
                        unlocked = connection.scalar(
                            sa.select(sa.func.pg_advisory_unlock(_LOCK_NAMESPACE, key))
                        )
                        connection.commit()
                        if not unlocked:
                            connection.invalidate()
                            raise ImpactSyncError("lock_release_failed")
                    except SQLAlchemyError:
                        connection.invalidate()
                        raise ImpactSyncError("lock_release_failed") from None
    except SQLAlchemyError:
        raise ImpactSyncError("database_error") from None
