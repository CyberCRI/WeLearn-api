from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.exc import SQLAlchemyError

from src.app.shared.domain.constants import SESSION_COOKIE_NAME
from src.app.shared.domain.impact_attribution import ImpactAttribution
from src.app.shared.utils.logger import logger as utils_logger
from src.app.shared.utils.requests import extract_session_cookie
from src.app.user.infra.keycloak import (
    KeycloakConfigError,
    KeycloakTokenError,
    KeycloakUnavailableError,
    decode_keycloak_token,
    extract_bearer_token,
)
from src.app.user.infra.queries import (
    get_guest_user_from_session_sync,
    get_keycloak_user_and_session_sync,
)

logger = utils_logger(__name__)


async def resolve_impact_attribution(request: Request) -> ImpactAttribution:
    """Read existing identity for telemetry; never authorize, create or link users."""
    unattributed = ImpactAttribution(principal_kind="unattributed")
    session_id = extract_session_cookie(request)
    if session_id is None and (
        request.cookies.get(SESSION_COOKIE_NAME) or request.headers.get("X-Session-Id")
    ):
        logger.warning("impact_attribution_unattributed invalid_session_format=true")
        return unattributed

    token = extract_bearer_token(request)
    if request.headers.get("Authorization") is not None and token is None:
        logger.warning("impact_attribution_unattributed invalid_authorization=true")
        return unattributed

    try:
        if token is not None:
            account = await run_in_threadpool(decode_keycloak_token, token)
            user_id, own_session_id = await run_in_threadpool(
                get_keycloak_user_and_session_sync, account.keycloak_id, session_id
            )
            if user_id is None:
                logger.info("impact_attribution_unattributed account_not_linked=true")
                return unattributed
            if session_id is not None and own_session_id is None:
                logger.warning("impact_attribution_unattributed session_mismatch=true")
                return unattributed
            return ImpactAttribution(principal_kind="account", welearn_user_id=user_id)

        if session_id is not None:
            user_id = await run_in_threadpool(
                get_guest_user_from_session_sync, session_id
            )
            if user_id is not None:
                return ImpactAttribution(
                    principal_kind="guest", welearn_user_id=user_id
                )
    except (
        KeycloakTokenError,
        KeycloakUnavailableError,
        KeycloakConfigError,
        SQLAlchemyError,
    ) as exc:
        logger.warning("impact_attribution_unattributed error=%s", type(exc).__name__)
        return unattributed

    logger.info("impact_attribution_unattributed no_verified_identity=true")
    return unattributed
