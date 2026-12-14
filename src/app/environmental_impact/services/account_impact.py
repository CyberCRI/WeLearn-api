"""Application configuration and database binding for account-impact reads."""

from uuid import UUID

from fastapi.concurrency import run_in_threadpool

from src.app.environmental_impact.domain.responses import AccountImpactResponse
from src.app.environmental_impact.domain.totals import ImpactQueryError
from src.app.environmental_impact.services.totals import get_account_impact_totals_sync
from src.app.shared.domain.exceptions import EnvironmentalImpactDisabledError
from src.app.shared.infra.db import WL_SQL
from src.app.shared.utils.dependencies import get_settings
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)


def _read_account_impact_sync(
    user_id: UUID, *, environment: str
) -> AccountImpactResponse:
    result = get_account_impact_totals_sync(
        WL_SQL().engine, user_id, environment=environment
    )
    return AccountImpactResponse.from_result(result)


async def get_account_impact_response(user_id: UUID) -> AccountImpactResponse:
    """Read totals for a server-resolved account UUID; does not authorize it."""
    settings = get_settings()
    if not settings.ENVIRONMENTAL_IMPACT_ENABLED:
        raise EnvironmentalImpactDisabledError()
    environment = settings.IMPACT_SOURCE_ENVIRONMENT
    if environment is None:
        logger.error("impact_totals_query_failed code=invalid_configuration")
        raise ImpactQueryError("invalid_configuration")
    return await run_in_threadpool(
        _read_account_impact_sync, user_id, environment=environment
    )
