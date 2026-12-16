# src/app/shared/infra/sessions.py
"""
Session lookups that several features need (chat, data_collection, user).
The rest of the session lifecycle stays in src/app/user/infra/queries.py.
"""

import uuid
from datetime import datetime

from sqlalchemy import select
from welearn_database.data.models import Session

from src.app.shared.domain.exceptions import SessionNotFoundError
from src.app.shared.infra.db import session_maker
from src.app.shared.utils.logger import logger as logger_utils

logger = logger_utils(__name__)


def get_user_from_session_id(session_id: uuid.UUID | None) -> uuid.UUID | None:
    """
    The user of a session that is still valid. An unknown or expired session
    raises SessionNotFoundError: an old cookie must not act as a credential.
    """
    if not session_id:
        return None

    with session_maker() as s:
        user_id = s.execute(
            select(Session.inferred_user_id).where(
                (Session.id == session_id) & (Session.end_at > datetime.now())
            )
        ).scalar_one_or_none()
    if user_id is None:
        raise SessionNotFoundError(f"Session with id {session_id} not found")
    logger.info("Valid session. user_id=%s session_id=%s", user_id, session_id)
    return user_id
