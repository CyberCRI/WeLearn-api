import hashlib
from typing import Optional
from uuid import UUID

from fastapi.concurrency import run_in_threadpool
from welearn_database.data.enumeration import AuthEventType

from src.app.shared.domain.exceptions import SessionNotFoundError
from src.app.shared.infra.sessions import get_user_from_session_id
from src.app.shared.utils.logger import logger as logger_utils
from src.app.user.infra.keycloak import KeycloakUnavailableError, KeycloakUser
from src.app.user.infra.keycloak_admin import (
    KeycloakUserExistsError,
    create_user,
    find_user_id_by_email,
    send_signup_email,
)
from src.app.user.infra.queries import get_or_create_user_from_keycloak_sync
from src.app.user.services.auth_events import record_auth_event

logger = logger_utils(__name__)


def email_fingerprint(email: str) -> str:
    """Short stable hash, to correlate log lines without logging the address."""
    return hashlib.sha256(email.encode()).hexdigest()[:12]


async def sign_up_user(
    email: str,
    first_name: Optional[str],
    last_name: Optional[str],
    session_uuid: Optional[UUID],
    referer: Optional[str],
    locale: Optional[str] = None,
) -> Optional[UUID]:
    """
    Create a Keycloak account for the email and the WeLearn user matching it.
    Keycloak emails the user a link to verify the email and set a password,
    in the locale when there is one (else the realm default).

    If the email already has an account nothing is created and None is
    returned: the caller answers the same way in both cases, so sign-up does
    not reveal which emails are registered.
    """
    if await find_user_id_by_email(email):
        logger.info(
            "Sign-up for an email that already has an account. email_sha256=%s",
            email_fingerprint(email),
        )
        return None

    try:
        keycloak_id = await create_user(email, first_name, last_name, locale)
    except KeycloakUserExistsError:
        # another request created it since the lookup
        logger.info(
            "Sign-up raced with another one for the same email. email_sha256=%s",
            email_fingerprint(email),
        )
        return None
    logger.info("Created keycloak user. keycloak_id=%s", keycloak_id)

    anonymous_user_id = None
    if session_uuid:
        try:
            anonymous_user_id = await run_in_threadpool(
                get_user_from_session_id, session_uuid
            )
        except SessionNotFoundError:
            logger.info("Session %s not found, ignoring it", session_uuid)

    # The anonymous user is linked only if it has no keycloak_id yet. One that
    # belongs to another account (another email, since this one was free) is
    # left alone and a new user is created instead.
    user_id, is_new_account = await run_in_threadpool(
        get_or_create_user_from_keycloak_sync, keycloak_id, anonymous_user_id, referer
    )

    # the guest's session, when the guest's user is the one that was linked
    session_id = session_uuid if user_id == anonymous_user_id else None
    # an email/password account: no identity provider
    account = KeycloakUser(keycloak_id=keycloak_id)
    await record_auth_event(AuthEventType.SIGNUP, user_id, account, session_id)
    if is_new_account:
        await record_auth_event(
            AuthEventType.ACCOUNT_CREATED, user_id, account, session_id
        )

    try:
        await send_signup_email(keycloak_id)
    except KeycloakUnavailableError as e:
        # the account exists: "forgot password" on the login page recovers it
        logger.error("Sign-up email not sent. keycloak_id=%s error=%s", keycloak_id, e)

    return user_id
