"""One-shot worker orchestration, not an ASGI request handler or scheduler."""

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from typing import Literal, Protocol

from pydantic import TypeAdapter, ValidationError
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.app.environmental_impact.domain.models import (
    ImpactReadWindow,
    ImpactRunInput,
    ImpactSource,
    NormalizedImpactRun,
    UTCDateTime,
)
from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncCounts,
    SyncOptions,
    SyncResult,
)
from src.app.environmental_impact.infra.impact_store import (
    ImpactStore,
    locked_impact_store,
)
from src.app.environmental_impact.infra.langsmith_reader import ImpactReadError
from src.app.environmental_impact.services.normalization import (
    ImpactRunRejectedError,
    normalize_impact_run,
)
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)
_datetime = TypeAdapter(UTCDateTime)


class ImpactReader(Protocol):
    source: ImpactSource
    endpoint: str

    def read_window(
        self, window: ImpactReadWindow
    ) -> AsyncIterator[ImpactRunInput]: ...


def _record_failure(store: ImpactStore, code: str, counts: SyncCounts) -> None:
    logger.error(
        "impact_sync_failed environment=%s code=%s processed_through=%s last_success_at=%s counts=%s",
        store.source.environment,
        code,
        store.state.processed_through,
        store.state.last_success_at,
        counts.model_dump(),
    )
    try:
        store.fail(code)
    except (ImpactSyncError, SQLAlchemyError):
        logger.error("impact_sync_failure_state_unavailable code=database_error")


def _read_window(
    source: ImpactSource,
    checkpoint: datetime | None,
    as_of: datetime,
    options: SyncOptions,
    reconciliation: ImpactReadWindow | None,
) -> ImpactReadWindow | None:
    coverage = source.tracking_started_at
    if reconciliation is not None and options.reconcile_days is not None:
        raise ImpactSyncError("invalid_window")
    if reconciliation is not None or options.reconcile_days is not None:
        if checkpoint is None:
            raise ImpactSyncError("reconciliation_before_sync")
        if reconciliation is not None:
            if (
                reconciliation.completed_from < coverage
                or reconciliation.completed_before > checkpoint
            ):
                raise ImpactSyncError("invalid_window")
            return reconciliation
        if checkpoint == coverage:
            return None
        lookback = timedelta(
            days=min(options.reconcile_days or 7, (checkpoint - coverage).days + 1)
        )
        return ImpactReadWindow(
            completed_from=checkpoint - min(lookback, checkpoint - coverage),
            completed_before=checkpoint,
        )
    try:
        end = as_of - options.settlement_delay
    except OverflowError:
        raise ImpactSyncError("invalid_window") from None
    if end < coverage or (checkpoint is not None and end < checkpoint):
        raise ImpactSyncError("invalid_window")
    if end == coverage or end == checkpoint:
        return None
    start = (
        checkpoint - min(options.overlap, checkpoint - coverage)
        if checkpoint
        else coverage
    )
    return ImpactReadWindow(completed_from=start, completed_before=end)


async def _ingest_window(
    store: ImpactStore,
    reader: ImpactReader,
    window: ImpactReadWindow,
    options: SyncOptions,
    counts: SyncCounts,
) -> None:
    batch: list[NormalizedImpactRun] = []

    def flush() -> None:
        written = store.write_batch(batch)
        counts.add_committed(written)
        batch.clear()

    async for candidate in reader.read_window(window):
        counts.fetched += 1
        try:
            normalized = normalize_impact_run(candidate, source=reader.source)
        except ImpactRunRejectedError as error:
            logger.warning("impact_sync_rejected code=%s", error.code)
            if error.code not in ("unsupported_provider", "unsupported_operation"):
                raise ImpactSyncError("normalization_failed") from None
            if any(run.run_id == candidate.id for run in batch) or store.knows_run(
                candidate.id
            ):
                raise ImpactSyncError("run_conflict") from None
            counts.rejected += 1
            continue
        if not (window.completed_from <= normalized.ended_at < window.completed_before):
            raise ImpactSyncError("invalid_window")
        batch.append(normalized)
        if len(batch) == options.batch_size:
            flush()
    if batch:
        flush()


async def synchronize_once(
    engine: Engine,
    reader: ImpactReader,
    *,
    as_of: datetime,
    options: SyncOptions = SyncOptions(),
    reconciliation: ImpactReadWindow | None = None,
) -> SyncResult:
    try:
        as_of = _datetime.validate_python(as_of)
    except ValidationError:
        raise ImpactSyncError("invalid_window") from None
    is_reconciliation = reconciliation is not None or options.reconcile_days is not None
    mode: Literal["incremental", "reconciliation"] = (
        "reconciliation" if is_reconciliation else "incremental"
    )
    logger.info(
        "impact_sync_attempt environment=%s mode=%s", reader.source.environment, mode
    )
    counts = SyncCounts()
    with locked_impact_store(
        engine, source=reader.source, endpoint=reader.endpoint
    ) as store:
        checkpoint = store.state.processed_through
        window = _read_window(reader.source, checkpoint, as_of, options, reconciliation)
        if window is None:
            return SyncResult(
                status="no_work",
                mode=mode,
                window=None,
                processed_through=checkpoint,
                counts=counts,
                last_success_at=store.state.last_success_at,
            )
        store.start()
        try:
            await _ingest_window(store, reader, window, options, counts)
            store.succeed(window, reconciliation=is_reconciliation)
        except ImpactReadError as error:
            _record_failure(store, error.code, counts)
            raise ImpactSyncError(error.code) from None
        except ImpactSyncError as error:
            _record_failure(store, error.code, counts)
            raise
        except SQLAlchemyError:
            _record_failure(store, "database_error", counts)
            raise ImpactSyncError("database_error") from None
        except asyncio.CancelledError:
            _record_failure(store, "cancelled", counts)
            raise
        result = SyncResult(
            status="completed",
            mode=mode,
            window=window,
            processed_through=(
                checkpoint if is_reconciliation else window.completed_before
            ),
            counts=counts,
            last_success_at=store.state.last_success_at,
        )
        logger.info(
            "impact_sync_completed environment=%s mode=%s processed_through=%s last_success_at=%s counts=%s",
            reader.source.environment,
            mode,
            result.processed_through,
            result.last_success_at,
            counts.model_dump(),
        )
        return result
