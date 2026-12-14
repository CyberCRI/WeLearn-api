"""One read-only statement for a consistent source-state/ledger snapshot."""

from uuid import UUID

import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.engine import Engine, RowMapping
from sqlalchemy.exc import SQLAlchemyError

from src.app.environmental_impact.domain.totals import (
    AccountImpactTotals,
    ImpactCoverage,
    ImpactQueryError,
    ImpactTotalsSnapshot,
    MetricTotal,
)
from src.app.environmental_impact.infra.impact_tables import (
    METRICS,
    ImpactSchemaUnavailableError,
    reflect_impact_tables,
)
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)


def _statement(
    states: sa.Table, runs: sa.Table, user_id: UUID, environment: str
) -> sa.Select:
    source = (
        sa.select(states)
        .where(states.c.environment == environment)
        .cte("impact_source")
    )
    covered = sa.and_(
        runs.c.source_id == source.c.id,
        runs.c.started_at >= source.c.coverage_started_at,
        runs.c.ended_at < source.c.processed_through,
    )
    columns = [sa.func.count().label("observed_run_count")]
    for metric in METRICS:
        status = runs.c[f"{metric}_status"]
        for bound in ("min", "max"):
            columns.append(
                sa.func.sum(runs.c[f"{metric}_{bound}"])
                .filter(status == "available")
                .label(f"{metric}_{bound}")
            )
        for value, name in (
            ("available", "contributing"),
            ("missing", "missing"),
            ("error", "error"),
            ("invalid", "invalid"),
        ):
            columns.append(
                sa.func.count()
                .filter(status == value)
                .label(f"{metric}_{name}_run_count")
            )
    account = (
        sa.select(*columns)
        .where(
            covered,
            runs.c.inferred_user_id == user_id,
            runs.c.attribution_status == "valid",
            runs.c.principal_kind == "account",
        )
        .correlate(source)
        .lateral("account_totals")
    )
    unallocated = (
        sa.select(1)
        .select_from(runs)
        .where(
            covered,
            sa.or_(
                runs.c.attribution_status != "valid",
                runs.c.principal_kind == "unattributed",
                runs.c.inferred_user_id.is_(None),
            ),
        )
        .correlate(source)
        .exists()
    )
    return sa.select(
        *source.c, *account.c, unallocated.label("has_unallocated_runs")
    ).select_from(source.join(account, sa.true()))


def _metric(row: RowMapping, metric: str) -> MetricTotal:
    return MetricTotal.model_validate(
        {
            "bounds": (
                {"minimum": row[f"{metric}_min"], "maximum": row[f"{metric}_max"]}
                if row[f"{metric}_min"] is not None
                else None
            ),
            **{
                f"{status}_run_count": row[f"{metric}_{status}_run_count"]
                for status in ("contributing", "missing", "error", "invalid")
            },
        }
    )


def read_account_impact_snapshot(
    engine: Engine, user_id: UUID, *, environment: str
) -> ImpactTotalsSnapshot | None:
    if engine.dialect.name != "postgresql":
        raise ImpactQueryError("invalid_configuration")
    try:
        with engine.connect() as connection:
            connection.execution_options(
                isolation_level="READ COMMITTED", postgresql_readonly=True
            )
            states, runs = reflect_impact_tables(connection)
            row = (
                connection.execute(_statement(states, runs, user_id, environment))
                .mappings()
                .one_or_none()
            )
            if row is None:
                return None
            return ImpactTotalsSnapshot(
                coverage=ImpactCoverage.model_validate(
                    {name: row[name] for name in ImpactCoverage.model_fields}
                ),
                totals=AccountImpactTotals(
                    observed_run_count=row["observed_run_count"],
                    energy_kwh=_metric(row, "energy_kwh"),
                    gwp_kgco2e=_metric(row, "gwp_kgco2e"),
                    water_l=_metric(row, "water_l"),
                ),
                has_unallocated_runs=row["has_unallocated_runs"],
            )
    except ImpactSchemaUnavailableError:
        logger.error("impact_totals_query_failed code=schema_unavailable")
        raise ImpactQueryError("schema_unavailable") from None
    except SQLAlchemyError:
        logger.error("impact_totals_query_failed code=database_error")
        raise ImpactQueryError("database_error") from None
    except ValidationError:
        logger.error("impact_totals_query_failed code=invalid_persisted_data")
        raise ImpactQueryError("invalid_persisted_data") from None
