"""Shared access to the externally migrated ledger; never creates tables."""

import sqlalchemy as sa
from sqlalchemy.engine import Connection
from sqlalchemy.exc import NoSuchTableError

METRICS = ("energy_kwh", "gwp_kgco2e", "water_l")
_RUN_FIELDS = {
    "run_id",
    "source_id",
    "trace_id",
    "operation",
    "principal_kind",
    "inferred_user_id",
    "attribution_status",
    "started_at",
    "ended_at",
    "first_ingested_at",
    "last_ingested_at",
    "model_has_error",
    "normalization_version",
    "warning_codes",
    "error_codes",
    "diagnostic_issues",
    *(
        f"{metric}_{field}"
        for metric in METRICS
        for field in ("status", "min", "max", "issue")
    ),
}
_STATE_FIELDS = {
    "id",
    "source_endpoint",
    "project_id",
    "environment",
    "coverage_started_at",
    "processed_through",
    "last_success_at",
    "last_attempt_at",
    "last_outcome",
    "failure_code",
    "reconciled_from",
    "reconciled_through",
}


class ImpactSchemaUnavailableError(RuntimeError):
    pass


def reflect_impact_tables(connection: Connection) -> tuple[sa.Table, sa.Table]:
    metadata = sa.MetaData()
    try:
        states, runs = (
            sa.Table(
                name,
                metadata,
                schema="user_related",
                autoload_with=connection,
                resolve_fks=False,
            )
            for name in ("llm_impact_sync_state", "llm_impact_run")
        )
    except NoSuchTableError:
        raise ImpactSchemaUnavailableError() from None
    if not _STATE_FIELDS <= set(states.c.keys()) or not _RUN_FIELDS <= set(
        runs.c.keys()
    ):
        raise ImpactSchemaUnavailableError()
    return states, runs
