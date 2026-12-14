import json
from collections.abc import Iterator
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from uuid import uuid4

import pytest
import sqlalchemy as sa
from psycopg2.errors import InsufficientPrivilege
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError

from src.app.environmental_impact.domain.totals import ImpactQueryError
from src.app.environmental_impact.infra.impact_tables import reflect_impact_tables
from src.app.environmental_impact.infra.totals_queries import _statement
from src.app.tests.environmental_impact.test_synchronization import (
    USER,
    FixtureReader,
    model_run,
    sync,
)
from src.app.tests.environmental_impact.test_totals import totals

PREFLIGHT = Path(__file__).resolve().parents[4] / "scripts" / "impact-api-readiness.sql"


@pytest.fixture
def api_reader(database_engine: Engine) -> Iterator[tuple[Engine, str]]:
    role = f"impact_api_reader_{uuid4().hex}"
    with database_engine.begin() as connection:
        connection.exec_driver_sql(
            f"CREATE ROLE {role} NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT"
        )
        connection.exec_driver_sql(f"GRANT USAGE ON SCHEMA user_related TO {role}")
        connection.exec_driver_sql(
            "GRANT SELECT ON user_related.llm_impact_sync_state, "
            f"user_related.llm_impact_run TO {role}"
        )
    engine = sa.create_engine(
        database_engine.url.set(drivername="postgresql+psycopg2"),
        connect_args={"options": f"-c role={role}"},
        hide_parameters=True,
    )
    try:
        yield engine, role
    finally:
        engine.dispose()
        with database_engine.begin() as connection:
            connection.exec_driver_sql(f"DROP OWNED BY {role}")
            connection.exec_driver_sql(f"DROP ROLE {role}")


def preflight(engine: Engine) -> list[dict[str, str | bool]]:
    checks: list[dict[str, str | bool]] = []
    with engine.connect() as connection:
        for statement in PREFLIGHT.read_text().split(";"):
            if statement.strip():
                result = connection.exec_driver_sql(statement)
                if result.returns_rows:
                    checks.extend(dict(row) for row in result.mappings())
    assert checks, "Readiness script returned no permission checks"
    return checks


def test_api_role_needs_only_usage_and_ledger_select(database_engine, api_reader):
    engine, role = api_reader
    sync(database_engine, FixtureReader([model_run()]))

    checks = preflight(engine)
    assert len(checks) == 2
    assert all(
        row["table_exists"]
        and row["schema_usage"]
        and row["can_select"]
        and not row["can_write"]
        for row in checks
    )
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT current_user").scalar_one() == role
        assert (
            connection.exec_driver_sql(
                "SELECT rolsuper FROM pg_roles WHERE rolname = current_user"
            ).scalar_one()
            is False
        )
    assert totals(engine).totals.observed_run_count == 1

    for table in ("llm_impact_sync_state", "llm_impact_run"):
        column = "source_id" if table == "llm_impact_run" else "environment"
        for statement in (
            f"INSERT INTO user_related.{table} DEFAULT VALUES",
            f"UPDATE user_related.{table} SET {column} = {column} WHERE false",
            f"DELETE FROM user_related.{table} WHERE false",
            f"TRUNCATE user_related.{table}",
        ):
            with pytest.raises(DBAPIError) as error, engine.begin() as connection:
                connection.exec_driver_sql(statement)
            assert isinstance(error.value.orig, InsufficientPrivilege)

    with database_engine.begin() as connection:
        connection.exec_driver_sql(
            f"REVOKE SELECT ON user_related.llm_impact_run FROM {role}"
        )
    assert any(not row["can_select"] for row in preflight(engine))
    with pytest.raises(ImpactQueryError, match="database_error"):
        totals(engine)
    with database_engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE user_related.llm_impact_run")
    missing = next(
        row for row in preflight(engine) if row["table_name"] == "llm_impact_run"
    )
    assert missing["table_exists"] is missing["can_select"] is False


def test_representative_account_query_latency(
    database_engine, api_reader, record_property
):
    engine, _ = api_reader
    sync(database_engine, FixtureReader([model_run()]))
    with database_engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO user_related.inferred_user "
                "SELECT md5('impact-reader-' || n)::uuid "
                "FROM generate_series(0, 999) AS n"
            )
        )
        states, runs = reflect_impact_tables(connection)
        sequence = sa.select(sa.func.generate_series(1, 100_000).label("n")).cte()
        replacements = {
            "run_id": sa.cast(
                sa.func.md5(sa.literal("impact-run-") + sa.cast(sequence.c.n, sa.Text)),
                sa.Uuid,
            ),
            "inferred_user_id": sa.case(
                (sequence.c.n <= 10_000, USER),
                else_=sa.cast(
                    sa.func.md5(
                        sa.literal("impact-reader-")
                        + sa.cast(sequence.c.n % 1000, sa.Text)
                    ),
                    sa.Uuid,
                ),
            ),
        }
        connection.execute(
            sa.insert(runs).from_select(
                list(runs.c.keys()),
                sa.select(
                    *(replacements.get(column.name, column) for column in runs.c)
                ).select_from(runs.join(sequence, sa.true())),
            )
        )
        typical_user = connection.execute(
            sa.select(runs.c.inferred_user_id)
            .where(runs.c.inferred_user_id != USER)
            .limit(1)
        ).scalar_one()
        connection.exec_driver_sql("ANALYZE user_related.llm_impact_run")
        connection.exec_driver_sql("ANALYZE user_related.llm_impact_sync_state")

    for name, user_id, expected in (
        ("typical", typical_user, 90),
        ("heavy", USER, 10_001),
        ("empty", uuid4(), 0),
    ):
        measurements = []
        for _ in range(20):
            started = perf_counter()
            result = totals(engine, user_id=user_id)
            measurements.append((perf_counter() - started) * 1000)
            assert result.totals.observed_run_count == expected
        statement = _statement(states, runs, user_id, "test").compile(
            dialect=engine.dialect, compile_kwargs={"literal_binds": True}
        )
        with engine.connect() as connection:
            connection.execution_options(postgresql_readonly=True)
            plan = connection.exec_driver_sql(
                f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {statement}"
            ).scalar_one()[0]
        report = {
            "ledger_rows": 100_001,
            "account_runs": expected,
            "samples": len(measurements),
            "query_p50_ms": round(median(measurements), 2),
            "query_p95_ms": round(
                quantiles(measurements, n=20, method="inclusive")[18], 2
            ),
            "sql_execution_ms": plan["Execution Time"],
            "shared_hit_blocks": plan["Plan"]["Shared Hit Blocks"],
            "shared_read_blocks": plan["Plan"]["Shared Read Blocks"],
        }
        record_property(f"impact_latency_{name}", json.dumps(report))
        print(f"impact_latency_{name}={json.dumps(report, sort_keys=True)}")
