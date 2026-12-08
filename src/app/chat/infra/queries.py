# src/app/chat/infra/queries.py
"""
The list of a user's chats: one user_related.thread row per chat, under the
chat feature, with the agent's thread id as its id. The conversation itself
stays in the LangGraph checkpoints.
"""

import uuid
from datetime import datetime

from sqlalchemy import delete, select
from welearn_database.data.models import Feature, Thread

from src.app.shared.infra.db import session_maker
from src.app.shared.infra.queries import get_feature_id

CHAT_FEATURE = "chat"
TITLE_MAX_LENGTH = 80

_CHAT_FEATURE_ID = select(Feature.id).where(Feature.title == CHAT_FEATURE)


def chat_title(query: str) -> str | None:
    """The first question on one line, cut to TITLE_MAX_LENGTH characters."""
    title = " ".join(query.split())
    if len(title) > TITLE_MAX_LENGTH:
        title = title[: TITLE_MAX_LENGTH - 1].rstrip() + "…"
    return title or None


def touch_chat_thread_sync(
    thread_id: uuid.UUID, user_id: uuid.UUID, title: str | None
) -> None:
    """
    Record a message in the chat: create its row with `title` on the first
    message, or move its updated_at (the title is kept).
    """
    with session_maker() as s:
        thread = s.get(Thread, thread_id)
        if thread is None:
            s.add(
                Thread(
                    id=thread_id,
                    inferred_user_id=user_id,
                    feature_id=get_feature_id(s, CHAT_FEATURE),
                    title=title,
                )
            )
        else:
            thread.updated_at = datetime.now()
        s.commit()


def list_chat_threads_sync(
    user_id: uuid.UUID, limit: int, offset: int
) -> list[tuple[uuid.UUID, str | None, datetime, datetime]]:
    """(id, title, created_at, updated_at) of the user's chats, latest used first."""
    with session_maker() as s:
        rows = s.execute(
            select(Thread.id, Thread.title, Thread.created_at, Thread.updated_at)
            .where(
                (Thread.inferred_user_id == user_id)
                & Thread.feature_id.in_(_CHAT_FEATURE_ID)
            )
            .order_by(Thread.updated_at.desc(), Thread.id)
            .limit(limit)
            .offset(offset)
        ).all()
        return [(r.id, r.title, r.created_at, r.updated_at) for r in rows]


def latest_chat_thread_sync(user_id: uuid.UUID) -> uuid.UUID | None:
    """The user's most recently used chat, or None."""
    rows = list_chat_threads_sync(user_id, limit=1, offset=0)
    return rows[0][0] if rows else None


def delete_chat_thread_sync(user_id: uuid.UUID, thread_id: uuid.UUID) -> bool:
    """Delete the user's chat row; False when the user has no such chat."""
    with session_maker() as s:
        result = s.execute(
            delete(Thread).where(
                (Thread.id == thread_id)
                & (Thread.inferred_user_id == user_id)
                & Thread.feature_id.in_(_CHAT_FEATURE_ID)
            )
        )
        s.commit()
        return result.rowcount > 0


def delete_chat_threads_sync(user_id: uuid.UUID) -> int:
    """Delete all user's chat row; returns the number of deleted rows"""
    with session_maker() as s:
        result = s.execute(
            delete(Thread).where(
                (Thread.inferred_user_id == user_id)
                & Thread.feature_id.in_(_CHAT_FEATURE_ID)
            )
        )
        s.commit()

        return result.rowcount
