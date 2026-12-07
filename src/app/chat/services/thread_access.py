"""
Ownership and list of chat threads.

The owner of a thread is written in the LangGraph checkpoint metadata. `AbstractChat.agent_message` puts the caller's user id
under `OWNER_METADATA_KEY` in the run config metadata, and LangGraph copies it
into every checkpoint the run writes. Every thread access reads the latest
checkpoint and compares that owner with the caller.

The owner is a user id, not a session id, so a thread survives a session
renewal and follows a guest who signs in (their user is linked to the account).

Each message of a known user also records the thread in user_related.thread
(`record_chat_message`), which lists the user's chats. A thread from before
that list has no row until its next message.
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional
from uuid import UUID

import psycopg
from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import AsyncRowFactory, DictRow

from src.app.chat.infra.queries import (
    chat_title,
    delete_chat_thread_sync,
    delete_chat_threads_sync,
    latest_chat_thread_sync,
    touch_chat_thread_sync,
)
from src.app.shared.domain.exceptions import SessionNotFoundError, ThreadNotFoundError
from src.app.shared.utils.db_errors import describe_error
from src.app.shared.utils.logger import logger as utils_logger
from src.app.shared.utils.requests import extract_session_cookie
from src.app.user.infra.queries import get_user_from_session_id

logger = utils_logger(__name__)

OWNER_METADATA_KEY = "owner_user_id"


async def resolve_caller_user_id(request: Request) -> Optional[UUID]:
    """
    The user of the request's session, or None when there is no session or it
    is unknown or expired. Nothing is created: a chat request only reads the
    session the client already has.
    """
    session_id = extract_session_cookie(request)
    if not session_id:
        return None
    try:
        return await run_in_threadpool(get_user_from_session_id, session_id)
    except SessionNotFoundError:
        logger.info("Chat request with unknown or expired session %s", session_id)
        return None


async def ensure_thread_access(
    memory: AsyncPostgresSaver,
    thread_id: UUID,
    user_id: Optional[UUID],
) -> None:
    """
    Raise ThreadNotFoundError unless the caller may use the thread.

    - no checkpoint: a new thread, allowed;
    - no owner in the metadata: a thread from before ownership was recorded,
      allowed (the caller's next message writes them as its owner);
    - an owner: allowed only for that user. A caller without a user cannot
      reach an owned thread.
    """
    checkpoint = await memory.aget_tuple(
        {"configurable": {"thread_id": str(thread_id)}}
    )
    if checkpoint is None:
        return

    owner = (checkpoint.metadata or {}).get(OWNER_METADATA_KEY)
    if owner is None:
        logger.info(
            "Thread without owner, access allowed. thread_id=%s user_id=%s",
            thread_id,
            user_id,
        )
        return

    if user_id is None or owner != str(user_id):
        logger.warning(
            "Thread owned by another user. thread_id=%s user_id=%s",
            thread_id,
            user_id,
        )
        raise ThreadNotFoundError()


async def ensure_thread_owner(
    memory: AsyncPostgresSaver,
    thread_id: UUID,
    user_id: Optional[UUID],
) -> None:
    """
    Raise ThreadNotFoundError unless the caller is the recorded owner of the
    thread. Stricter than `ensure_thread_access`, for destructive operations: a
    missing thread, a thread without owner (from before ownership was
    recorded) and a caller without a user are all refused.
    """
    if user_id is None:
        logger.info("Thread owner check without user. thread_id=%s", thread_id)
        raise ThreadNotFoundError()

    checkpoint = await memory.aget_tuple(
        {"configurable": {"thread_id": str(thread_id)}}
    )
    owner = (checkpoint.metadata or {}).get(OWNER_METADATA_KEY) if checkpoint else None
    if owner != str(user_id):
        logger.warning(
            "Thread missing, without owner or owned by another user. "
            "thread_id=%s user_id=%s",
            thread_id,
            user_id,
        )
        raise ThreadNotFoundError()


@asynccontextmanager
async def _agent_memory(
    db_uri: str, async_dict_row_factory: AsyncRowFactory[DictRow]
) -> AsyncIterator[AsyncPostgresSaver]:
    """A checkpointer on its own connection to the `agent_related` schema."""
    async with await psycopg.AsyncConnection[DictRow].connect(
        db_uri,
        autocommit=True,
        prepare_threshold=0,
        row_factory=async_dict_row_factory,
    ) as conn:
        await conn.execute("SET SEARCH_PATH to agent_related")
        yield AsyncPostgresSaver(conn)


@asynccontextmanager
async def accessible_thread_memory(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    thread_id: UUID,
    user_id: Optional[UUID],
) -> AsyncIterator[AsyncPostgresSaver]:
    """A checkpointer for a thread the caller may use (ThreadNotFoundError otherwise), on
    its own connection."""
    async with _agent_memory(db_uri, async_dict_row_factory) as memory:
        await ensure_thread_access(memory, thread_id, user_id)
        yield memory


async def check_thread_access(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    thread_id: UUID,
    user_id: Optional[UUID],
) -> None:
    """`ensure_thread_access` on its own connection, for callers without one."""
    async with _agent_memory(db_uri, async_dict_row_factory) as memory:
        await ensure_thread_access(memory, thread_id, user_id)


async def record_chat_message(
    thread_id: UUID, user_id: Optional[UUID], query: str
) -> None:
    """
    Record a message of the user in the thread's row, so the chat is listed.
    Nothing for a caller without a user. A failure is only logged: the list
    is a convenience, the chat goes on.
    """
    if user_id is None:
        return
    try:
        await run_in_threadpool(
            touch_chat_thread_sync, thread_id, user_id, chat_title(query)
        )
    except Exception as e:
        logger.error(
            "Chat thread not recorded. thread_id=%s error=%s",
            thread_id,
            describe_error(e),
        )


async def find_latest_thread(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    user_id: UUID,
) -> Optional[UUID]:
    """
    The user's most recently used thread, or None when the user has none.

    Read from the list of chats first. A user whose threads all predate the
    list (or a failing read) falls back to the newest checkpoint owned by the
    user.
    """
    try:
        latest = await run_in_threadpool(latest_chat_thread_sync, user_id)
    except Exception as e:
        logger.error("Chat thread list unreadable: %s", describe_error(e))
        latest = None
    if latest is not None:
        return latest
    return await _find_latest_checkpoint_thread(
        db_uri=db_uri, async_dict_row_factory=async_dict_row_factory, user_id=user_id
    )


async def _find_latest_checkpoint_thread(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    user_id: UUID,
) -> Optional[UUID]:
    """
    The thread of the user's most recent checkpoint. LangGraph orders
    checkpoints by checkpoint_id DESC, a time-ordered uuid6, so the first one
    is the newest across all the user's threads.
    """
    # ponytail: jsonb `@>` scan of agent_related.checkpoints without an index,
    # acceptable because it runs once per login, and only for a user with no
    # listed chat.
    async with _agent_memory(db_uri, async_dict_row_factory) as memory:
        # consumed to the end (one row at most): leaving `alist` early would keep
        # its cursor and the saver lock open until the generator is collected
        latest = [
            checkpoint
            async for checkpoint in memory.alist(
                None, filter={OWNER_METADATA_KEY: str(user_id)}, limit=1
            )
        ]
    if not latest:
        return None
    return UUID(latest[0].config["configurable"]["thread_id"])


async def delete_owned_thread(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    thread_id: UUID,
    user_id: Optional[UUID],
) -> None:
    """
    Delete the thread's checkpoints, blobs and writes, after checking that the
    caller owns it (ThreadNotFoundError otherwise), then its row in the list.
    The chat messages recorded in user_related.chat_message are research data
    and are kept.

    A listed thread without checkpoints (a delete that stopped after them, or
    a first message that failed before any) loses its row alone, so it can
    always be removed from the list.
    """
    async with _agent_memory(db_uri, async_dict_row_factory) as memory:
        try:
            await ensure_thread_owner(memory, thread_id, user_id)
        except ThreadNotFoundError:
            if user_id is None or not await run_in_threadpool(
                delete_chat_thread_sync, user_id, thread_id
            ):
                raise
            logger.info(
                "Thread row deleted. thread_id=%s user_id=%s", thread_id, user_id
            )
            return
        await memory.adelete_thread(str(thread_id))
    await run_in_threadpool(delete_chat_thread_sync, user_id, thread_id)
    logger.info("Thread deleted. thread_id=%s user_id=%s", thread_id, user_id)


async def delete_all_owned_threads(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    user_id: Optional[UUID],
) -> int:
    """
    Delete every thread the user owns: the checkpoints, blobs and writes of
    each, then the user's list of chats. The threads from before that list
    have no row but are deleted too, so the restore at the next sign-in can't
    bring one back. The chat messages recorded in user_related.chat_message
    are research data and are kept.

    Returns the number of chats taken off the list. 0 for a caller without a
    user, who owns nothing.
    """
    if user_id is None:
        return 0

    async with _agent_memory(db_uri, async_dict_row_factory) as memory:
        thread_ids = {
            checkpoint.config["configurable"]["thread_id"]
            async for checkpoint in memory.alist(
                None, filter={OWNER_METADATA_KEY: str(user_id)}
            )
        }
        for thread_id in thread_ids:
            await memory.adelete_thread(thread_id)

    deleted = await run_in_threadpool(delete_chat_threads_sync, user_id)
    logger.info(
        "All threads deleted. user_id=%s threads=%s listed=%s",
        user_id,
        len(thread_ids),
        deleted,
    )

    return deleted
