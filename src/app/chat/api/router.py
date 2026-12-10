import uuid
from typing import Annotated, Dict, cast
from uuid import UUID

import psycopg
from fastapi import APIRouter, BackgroundTasks, Body, Depends, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import AsyncRowFactory, DictRow, dict_row

from src.app.chat.domain import models
from src.app.chat.infra.queries import list_chat_threads_sync
from src.app.chat.services.abst_chat import get_chat_service
from src.app.chat.services.chat_utils import _resolve_thread_id, _stream_agent_response
from src.app.chat.services.helpers import (
    enforce_citation_provenance,
    latest_tool_docs,
    validate_citations,
)
from src.app.chat.services.thread_access import (
    accessible_thread_memory,
    check_thread_access,
    delete_all_owned_threads,
    delete_owned_thread,
    ensure_thread_access,
    find_latest_thread,
    record_chat_message,
    resolve_caller_user_id,
)
from src.app.data_collection.services.data_collection import get_data_collection_service
from src.app.search.services.search import SearchService, get_search_service
from src.app.shared.api.ai_generated import mark_ai_generated
from src.app.shared.domain.exceptions import EmptyQueryError, bad_request
from src.app.shared.domain.responses import ErrorResponse
from src.app.shared.utils.db_errors import describe_error
from src.app.shared.utils.dependencies import get_settings
from src.app.shared.utils.logger import logger as utils_logger
from src.app.shared.utils.requests import extract_session_cookie
from src.app.user.services.guest_quota import (
    GUEST_QUOTA_RESPONSES,
    GuestQuota,
    guest_quota,
)

logger = utils_logger(__name__)


async def _validated_answer(
    res: Dict,
    query: str,
    thread_id: UUID,
    chatfactory,
    memory: AsyncPostgresSaver | None,
) -> tuple[str, list | None]:
    """
    FIX01: the agent's answer with only the citations that point to documents
    the model was given, and its documents. When validation changed the answer
    and the thread is checkpointed, the validated text of this turn's model
    messages (the AI messages after the last human message) is stored in the
    checkpoint, so history and later turns see what the user saw. A failure to
    store it is logged and does not affect the answer returned.
    """
    messages = res["messages"]
    docs = latest_tool_docs(messages)
    raw_content = cast(str, messages[-1].content)
    content = enforce_citation_provenance(raw_content, docs or [], query, thread_id)
    if memory is None or content == raw_content:
        return content, docs

    turn_ids: list[str] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.id:
            turn_ids.insert(0, message.id)
    try:
        await chatfactory.agent_store_validated_answer(
            thread_id,
            memory,
            turn_ids,
            lambda text: validate_citations(text, docs, query=query).text,
        )
    except Exception as e:
        logger.error(
            "Validated answer not persisted thread_id=%s error=%s",
            thread_id,
            describe_error(e),
        )
    return content, docs


router = APIRouter()

settings = get_settings()


# libpq key=value string, not a URL, so special characters in the password are safe
DB_URI = settings.postgres_conninfo()

# psycopg exposes dict_row with a BaseCursor annotation, while AsyncConnection.connect
# expects an async row factory type. Runtime is valid; cast keeps static typing happy.
ASYNC_DICT_ROW_FACTORY = cast(AsyncRowFactory[DictRow], dict_row)

THREAD_NOT_FOUND_RESPONSE = {
    404: {
        "model": ErrorResponse,
        "description": "Thread not found or owned by another user (code THREAD_NOT_FOUND)",
    },
}

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _build_agent_trace_context(
    *,
    endpoint: str,
    session_id: UUID | None,
    thread_id: UUID,
    body: models.AgentContext,
) -> models.TraceContext:
    env = settings.ENV
    return {
        "endpoint": endpoint,
        "feature": "chat_agent",
        "environment": env,
        "session_id": str(session_id) if session_id else None,
        "thread_id": str(thread_id),
        "query_length": len(body.query or ""),
        "sdg_filter": body.sdg_filter,
        "corpora": list(body.corpora) if body.corpora else None,
    }


def get_agent_params(
    body: Annotated[
        models.AgentContext,
        Body(
            description="Agent request payload with query, optional thread, and filters."
        ),
    ],
) -> models.AgentContext:
    if not body.query or body.query == "":
        e = EmptyQueryError()
        bad_request(message=e.message, msg_code=e.msg_code)

    return models.AgentContext(
        query=body.query,
        thread_id=body.thread_id,
        corpora=body.corpora,
        sdg_filter=body.sdg_filter,
    )


@router.get("/chat/history", responses=THREAD_NOT_FOUND_RESPONSE)
async def get_chat_history(
    request: Request,
    thread_id: UUID,
    chatfactory=Depends(get_chat_service),
) -> list[Dict[str, str | list[Dict[str, str]] | None]]:
    user_id = await resolve_caller_user_id(request)
    async with accessible_thread_memory(
        db_uri=DB_URI,
        async_dict_row_factory=ASYNC_DICT_ROW_FACTORY,
        thread_id=thread_id,
        user_id=user_id,
    ) as memory:

        res = await chatfactory.agent_get_history(thread_id=thread_id, memory=memory)
        return res


@router.get(
    "/chat/threads",
    summary="Chat Threads",
    description="The caller's chats, most recently used first. Empty without a session. A chat from before this list appears in it at its next message.",
    response_model=models.ChatThreadsResponse,
)
async def get_chat_threads(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> models.ChatThreadsResponse:
    user_id = await resolve_caller_user_id(request)
    if user_id is None:
        return models.ChatThreadsResponse(threads=[])

    rows = await run_in_threadpool(list_chat_threads_sync, user_id, limit, offset)
    return models.ChatThreadsResponse(
        threads=[
            models.ChatThreadRead(
                thread_id=thread_id,
                title=title,
                created_at=created_at,
                updated_at=updated_at,
            )
            for thread_id, title, created_at, updated_at in rows
        ]
    )


# declared before /chat/threads/{thread_id} so "latest" is never read as an id
@router.get(
    "/chat/threads/latest",
    summary="Latest Chat Thread",
    description="Thread of the caller's most recent message, to reopen it after a sign-in on any device. Null without a session or without any thread.",
    response_model=models.LatestChatThreadResponse,
)
async def get_latest_chat_thread(request: Request) -> models.LatestChatThreadResponse:
    user_id = await resolve_caller_user_id(request)
    if user_id is None:
        return models.LatestChatThreadResponse(thread_id=None)

    thread_id = await find_latest_thread(
        db_uri=DB_URI,
        async_dict_row_factory=ASYNC_DICT_ROW_FACTORY,
        user_id=user_id,
    )
    return models.LatestChatThreadResponse(thread_id=thread_id)


@router.delete(
    "/chat/threads/{thread_id}",
    summary="Delete Chat Thread",
    description="Delete a thread owned by the caller: its LangGraph checkpoints, blobs and writes, and its entry in the list of chats. 404 when the thread does not exist, has no recorded owner or belongs to another user.",
    response_model=models.ChatThreadDeletedResponse,
    responses=THREAD_NOT_FOUND_RESPONSE,
)
async def delete_chat_thread(
    request: Request, thread_id: UUID
) -> models.ChatThreadDeletedResponse:
    user_id = await resolve_caller_user_id(request)
    await delete_owned_thread(
        db_uri=DB_URI,
        async_dict_row_factory=ASYNC_DICT_ROW_FACTORY,
        thread_id=thread_id,
        user_id=user_id,
    )
    return models.ChatThreadDeletedResponse(thread_id=thread_id)


@router.delete(
    "/chat/threads",
    summary="Delete All Chat Threads",
    description="Delete every chat the caller owns: their LangGraph checkpoints, blobs and writes, chats from before the list included, then the list of chats. deleted counts the chats taken off the list. 0 without a session.",
    response_model=models.ChatThreadsDeletedResponse,
)
async def delete_chat_threads(request: Request) -> models.ChatThreadsDeletedResponse:
    user_id = await resolve_caller_user_id(request)
    deleted = await delete_all_owned_threads(
        db_uri=DB_URI, async_dict_row_factory=ASYNC_DICT_ROW_FACTORY, user_id=user_id
    )
    return models.ChatThreadsDeletedResponse(deleted=deleted)


@router.get(
    "/chat/threads/{thread_id}/docs",
    summary="Chat Thread Documents",
    description="Gets the list of last documents tied to the chat thread, empty when it had none. 404 when the thread belongs to another user.",
    response_model=models.ChatThreadDocsResponse,
    responses=THREAD_NOT_FOUND_RESPONSE,
)
async def get_chat_thread_docs(
    request: Request,
    thread_id: UUID,
    chatfactory=Depends(get_chat_service),
) -> models.ChatThreadDocsResponse:
    user_id = await resolve_caller_user_id(request)
    async with accessible_thread_memory(
        db_uri=DB_URI,
        async_dict_row_factory=ASYNC_DICT_ROW_FACTORY,
        thread_id=thread_id,
        user_id=user_id,
    ) as memory:
        res = await chatfactory.agent_get_latest_docs(
            thread_id=thread_id, memory=memory
        )

        return models.ChatThreadDocsResponse(thread_id=thread_id, docs=res or [])


@router.post(
    "/chat/agent_stream",
    dependencies=[Depends(mark_ai_generated)],
    summary="Agent Response Stream",
    description="This endpoint streams an agent response to the user's message and ends with the full response payload.",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}},
        **THREAD_NOT_FOUND_RESPONSE,
        **GUEST_QUOTA_RESPONSES,
    },
)
async def agent_stream_response(
    request: Request,
    background_tasks: BackgroundTasks,
    body: models.AgentContext = Depends(get_agent_params),
    chatfactory=Depends(get_chat_service),
    sp: SearchService = Depends(get_search_service),
    data_collection=Depends(get_data_collection_service),
    quota: GuestQuota = Depends(guest_quota("chat")),
) -> StreamingResponse:
    session_id = extract_session_cookie(request)
    thread_id = _resolve_thread_id(body.thread_id)
    trace_context = _build_agent_trace_context(
        endpoint="/api/v1/qna/chat/agent_stream",
        session_id=session_id,
        thread_id=thread_id,
        body=body,
    )

    if body.query is None:
        raise EmptyQueryError()

    user_id = await resolve_caller_user_id(request)
    if body.thread_id:
        # checked before the response starts, so a 404 can still be sent
        await check_thread_access(
            db_uri=DB_URI,
            async_dict_row_factory=ASYNC_DICT_ROW_FACTORY,
            thread_id=thread_id,
            user_id=user_id,
        )
    # counted before the response starts, so a 403 can still be sent
    await quota.consume()
    await record_chat_message(thread_id, user_id, body.query)

    return StreamingResponse(
        content=_stream_agent_response(
            db_uri=DB_URI,
            async_dict_row_factory=ASYNC_DICT_ROW_FACTORY,
            body=body,
            chatfactory=chatfactory,
            sp=sp,
            background_tasks=background_tasks,
            data_collection=data_collection,
            session_id=session_id,
            thread_id=thread_id,
            trace_context=trace_context,
            owner_user_id=user_id,
            on_failure=quota.refund,
        ),
        media_type="text/event-stream",
        headers={**SSE_HEADERS, **quota.headers},
    )


@router.post(
    "/chat/agent",
    dependencies=[Depends(mark_ai_generated)],
    operation_id="chat_agent_response",
    summary="Agent Response",
    description="This endpoint is used to get an agent response to the user's message",
    response_model=models.AgentResponse,
    responses={**THREAD_NOT_FOUND_RESPONSE, **GUEST_QUOTA_RESPONSES},
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "new_thread": {
                            "summary": "Start a new agent thread",
                            "value": {
                                "query": "How can communities improve clean water access?",
                                "corpora": ["conversation"],
                                "sdg_filter": [6],
                            },
                        },
                        "existing_thread": {
                            "summary": "Continue an existing thread",
                            "value": {
                                "query": "Can you give 3 concrete actions?",
                                "thread_id": "6fca8d02-0bc2-48a5-9c95-4942ca57e651",
                                "corpora": ["conversation"],
                                "sdg_filter": [6],
                            },
                        },
                    }
                }
            }
        }
    },
)
async def agent_response(
    request: Request,
    background_tasks: BackgroundTasks,
    body: models.AgentContext = Depends(get_agent_params),
    chatfactory=Depends(get_chat_service),
    sp: SearchService = Depends(get_search_service),
    data_collection=Depends(get_data_collection_service),
    quota: GuestQuota = Depends(guest_quota("chat")),
):
    session_id = extract_session_cookie(request)

    thread_id = body.thread_id if body.thread_id else None

    if not thread_id:
        logger.info("No thread_id provided. Generating new thread_id.")
        thread_id = uuid.uuid4()

    trace_context = _build_agent_trace_context(
        endpoint="/api/v1/qna/chat/agent",
        session_id=session_id,
        thread_id=thread_id,
        body=body,
    )

    if body.query is None:
        raise EmptyQueryError()

    user_id = await resolve_caller_user_id(request)

    if thread_id:
        async with await psycopg.AsyncConnection[DictRow].connect(
            DB_URI,
            autocommit=True,
            prepare_threshold=0,
            row_factory=ASYNC_DICT_ROW_FACTORY,
        ) as conn:
            await conn.execute("SET SEARCH_PATH to agent_related")
            await conn.commit()

            memory = AsyncPostgresSaver(conn)
            if body.thread_id:
                await ensure_thread_access(memory, thread_id, user_id)

            async with quota.spend():
                await record_chat_message(thread_id, user_id, body.query)
                res = await chatfactory.agent_message(
                    query=body.query,
                    memory=memory,
                    thread_id=thread_id,
                    corpora=body.corpora,
                    sdg_filter=body.sdg_filter,
                    sp=sp,
                    background_tasks=background_tasks,
                    trace_context=trace_context,
                    owner_user_id=user_id,
                )
            content, docs = await _validated_answer(
                res, body.query, thread_id, chatfactory, memory
            )
    else:
        async with quota.spend():
            res = await chatfactory.agent_message(
                query=body.query,
                corpora=body.corpora,
                sdg_filter=body.sdg_filter,
                sp=sp,
                trace_context=trace_context,
            )
        content, docs = await _validated_answer(
            res, body.query, thread_id, chatfactory, None
        )

    agent_ans = {
        "content": content,
        "docs": docs,
        "thread_id": thread_id,
    }

    try:
        _, message_id = await data_collection.register_chat_data(
            session_id=session_id,
            user_query=body.query,
            conversation_id=thread_id,
            answer_content=content,
            sources=docs,
        )

        agent_ans = {
            **agent_ans,
            "message_id": message_id,
            "thread_id": thread_id,
        }

        return agent_ans
    except Exception as e:
        logger.error("Error while registering chat data: %s", describe_error(e))

    return agent_ans
