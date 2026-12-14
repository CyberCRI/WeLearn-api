from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic import TypeAdapter, ValidationError
from sqlalchemy.engine import Engine

from src.app.environmental_impact.domain.models import ImpactEnvironment, UTCDateTime
from src.app.environmental_impact.domain.totals import (
    AccountImpactResult,
    ImpactQueryError,
)
from src.app.environmental_impact.infra.totals_queries import (
    read_account_impact_snapshot,
)
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)
_environment = TypeAdapter(ImpactEnvironment)
_datetime = TypeAdapter(UTCDateTime)
_user_id = TypeAdapter(UUID)
_STALE_AFTER = timedelta(minutes=15)


def get_account_impact_totals_sync(
    engine: Engine,
    user_id: UUID,
    *,
    environment: str,
    as_of: datetime | None = None,
) -> AccountImpactResult:
    """Call with a server-resolved UUID and trusted server environment."""
    try:
        environment = _environment.validate_python(environment)
        user_id = _user_id.validate_python(user_id)
        now = _datetime.validate_python(
            as_of if as_of is not None else datetime.now(UTC)
        )
    except ValidationError:
        logger.error("impact_totals_query_failed code=invalid_configuration")
        raise ImpactQueryError("invalid_configuration") from None
    snapshot = read_account_impact_snapshot(engine, user_id, environment=environment)
    if snapshot is None or snapshot.coverage.processed_through is None:
        return AccountImpactResult(
            status="unavailable",
            unavailable_reason=(
                "source_not_initialized" if snapshot is None else "sync_never_succeeded"
            ),
            coverage=snapshot.coverage if snapshot else None,
            totals=None,
            freshness="unavailable",
            sync_lag_seconds=None,
            has_unallocated_runs=None,
        )
    coverage = snapshot.coverage
    checkpoint = coverage.processed_through
    assert checkpoint is not None
    lag = now - checkpoint
    stale = (
        lag > _STALE_AFTER or lag < timedelta(0) or coverage.last_outcome == "failed"
    )
    return AccountImpactResult(
        status=(
            "recorded_usage"
            if snapshot.totals.observed_run_count
            else "no_recorded_usage"
        ),
        coverage=coverage,
        totals=snapshot.totals,
        freshness="stale" if stale else "fresh",
        sync_lag_seconds=lag.total_seconds(),
        has_unallocated_runs=snapshot.has_unallocated_runs,
    )
