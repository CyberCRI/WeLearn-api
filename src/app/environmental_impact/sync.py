"""Explicit one-shot worker: python -m src.app.environmental_impact.sync --help."""

import argparse
import asyncio
import json
import os
import signal
import sys
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic import SecretStr, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import ArgumentError, SQLAlchemyError

from src.app.environmental_impact.domain.models import ImpactReadWindow, ImpactSource
from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncOptions,
)


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synchronize approved LangSmith impacts once"
    )
    parser.add_argument("--environment", required=True)
    parser.add_argument("--project-id", required=True, type=UUID)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--tracking-start", required=True)
    parser.add_argument("--workspace-id", type=UUID)
    parser.add_argument("--overlap-minutes", type=int, default=15)
    parser.add_argument("--settlement-minutes", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--reconcile-days", type=int)
    parser.add_argument("--reconcile-from")
    parser.add_argument("--reconcile-before")
    return parser.parse_args(argv)


async def _run_job(
    engine: Engine,
    source: ImpactSource,
    args: argparse.Namespace,
    api_key: SecretStr,
    options: SyncOptions,
    reconciliation: ImpactReadWindow | None,
) -> str:
    from src.app.environmental_impact.infra.langsmith_reader import (
        LangSmithImpactReader,
    )
    from src.app.environmental_impact.services.synchronization import synchronize_once

    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        async with LangSmithImpactReader(
            source=source,
            endpoint=args.endpoint,
            api_key=api_key,
            workspace_id=args.workspace_id,
        ) as reader:
            result = await synchronize_once(
                engine,
                reader,
                as_of=datetime.now(UTC),
                options=options,
                reconciliation=reconciliation,
            )
            reported_at = datetime.now(UTC)
            report = result.model_dump(mode="json")
            report.update(
                environment=source.environment,
                reported_at=reported_at.isoformat(),
                sync_lag_seconds=(
                    (reported_at - result.processed_through).total_seconds()
                    if result.processed_through is not None
                    else None
                ),
            )
            return json.dumps(report)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    # Shared logging normally loads .env; a standalone job must use only explicit env.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    from src.app.environmental_impact.infra.langsmith_reader import ImpactReadError

    try:
        source = ImpactSource(
            project_id=args.project_id,
            environment=args.environment,
            tracking_started_at=args.tracking_start,
        )
        options = SyncOptions(
            overlap=timedelta(minutes=args.overlap_minutes),
            settlement_delay=timedelta(minutes=args.settlement_minutes),
            batch_size=args.batch_size,
            reconcile_days=args.reconcile_days,
        )
        if bool(args.reconcile_from) != bool(args.reconcile_before):
            raise ImpactSyncError("invalid_configuration")
        reconciliation = (
            ImpactReadWindow(
                completed_from=args.reconcile_from,
                completed_before=args.reconcile_before,
            )
            if args.reconcile_from
            else None
        )
        if reconciliation is not None and options.reconcile_days is not None:
            raise ImpactSyncError("invalid_configuration")
        database_url = os.environ.get("IMPACT_DATABASE_URL", "")
        api_key = os.environ.get("IMPACT_LANGSMITH_API_KEY", "")
        if not database_url or not api_key.strip():
            raise ImpactSyncError("missing_job_credentials")
        url = make_url(database_url)
        if url.drivername not in ("postgresql", "postgresql+psycopg"):
            raise ImpactSyncError("invalid_configuration")
        url = url.set(drivername="postgresql+psycopg")
        # A session lock cannot be used through transaction-pooling middleware.
        engine = create_engine(
            url, echo=False, hide_parameters=True, pool_size=1, max_overflow=0
        )
        try:
            print(
                asyncio.run(
                    _run_job(
                        engine,
                        source,
                        args,
                        SecretStr(api_key),
                        options,
                        reconciliation,
                    )
                )
            )
        finally:
            engine.dispose()
    except (ImpactSyncError, ImpactReadError) as error:
        print(json.dumps({"status": "failed", "code": error.code}), file=sys.stderr)
        return 75 if error.code == "source_locked" else 1
    except (ValidationError, ArgumentError, ValueError, OverflowError):
        print('{"status":"failed","code":"invalid_configuration"}', file=sys.stderr)
        return 1
    except SQLAlchemyError:
        print('{"status":"failed","code":"database_error"}', file=sys.stderr)
        return 1
    except (asyncio.CancelledError, KeyboardInterrupt):
        print('{"status":"failed","code":"cancelled"}', file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
