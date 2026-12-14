import json
import uuid
from typing import Any, AsyncGenerator, Awaitable, Callable, cast
from uuid import UUID

import psycopg
from fastapi import BackgroundTasks
from fastapi.encoders import jsonable_encoder
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import AsyncRowFactory, DictRow

from src.app.chat.domain import models
from src.app.chat.services.helpers import validate_citations
from src.app.search.services.search import SearchService
from src.app.shared.domain.impact_attribution import ImpactAttribution
from src.app.shared.utils.db_errors import describe_error
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)


def _format_sse_event(data: str) -> str:
    lines = data.splitlines()
    return "".join(f"data: {line}\n" for line in lines) + "\n"


def _resolve_thread_id(thread_id: UUID | None) -> UUID:
    if thread_id:
        return thread_id

    logger.info("No thread_id provided. Generating new thread_id.")
    return uuid.uuid4()


def _update_agent_stream_state(
    chunk: dict[str, Any],
    current_final_content: str,
    current_docs: Any,
) -> tuple[str, Any]:
    status = chunk.get("status")
    docs = current_docs
    final_content = current_final_content

    if status == "processing" and chunk.get("docs"):
        docs = chunk["docs"]
    elif status == "streaming":
        final_content += cast(str, chunk.get("content", ""))

    return final_content, docs


def _serialize_agent_stream_chunk(chunk: dict[str, Any]) -> str:
    payload = {
        "content": chunk.get("content"),
        "status": chunk.get("status"),
        "step": chunk.get("step"),
        "label": chunk.get("label"),
        "docs": chunk.get("docs"),
    }

    return json.dumps(jsonable_encoder(payload))


async def _stream_agent_with_memory(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    chatfactory: Any,
    body: models.AgentContext,
    sp: SearchService,
    background_tasks: BackgroundTasks,
    thread_id: UUID,
    trace_context: models.TraceContext | None = None,
    owner_user_id: UUID | None = None,
    impact_attribution: ImpactAttribution | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    async with await psycopg.AsyncConnection[DictRow].connect(
        db_uri,
        autocommit=True,
        prepare_threshold=0,
        row_factory=async_dict_row_factory,
    ) as conn:
        await conn.execute("SET SEARCH_PATH to agent_related")
        await conn.commit()

        memory = AsyncPostgresSaver(conn)
        stream = await chatfactory.agent_message(
            query=body.query,
            memory=memory,
            thread_id=thread_id,
            corpora=body.corpora,
            sdg_filter=body.sdg_filter,
            sp=sp,
            background_tasks=background_tasks,
            streamed_ans=True,
            trace_context=trace_context,
            owner_user_id=owner_user_id,
            impact_attribution=impact_attribution,
        )

        docs_found = False
        async for chunk in stream:
            if chunk.get("status") == "processing" and chunk.get("docs"):
                docs_found = True
            yield chunk

        if not docs_found:
            # No tool call this turn — fall back to the last known results
            # instead of leaving the client with no docs at all.
            docs = await chatfactory.agent_get_latest_docs(thread_id, memory)
            yield {"status": "docs_final", "docs": docs}


def _build_final_stream_payload(
    *,
    final_content: str,
    streamed_content: str,
    has_streamed_content: bool,
    docs: Any,
    thread_id: UUID,
    citations_removed: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "content": final_content,
        "status": "stop",
        "docs": docs,
        "thread_id": thread_id,
        "citations_removed": citations_removed,
    }

    if has_streamed_content:
        # the client appends every `content` it receives, so the streamed text
        # is not sent again there; when the citation check changed it, the whole
        # answer goes in `final_content` for the client to replace it with
        payload["content"] = ""
        if final_content != streamed_content:
            payload["final_content"] = final_content

    return payload


def _build_stream_error_payload(thread_id: UUID) -> dict[str, Any]:
    return {
        "status": "error",
        "detail": {
            "message": "An error occurred while generating the answer.",
            "code": "CHAT_STREAM_ERROR",
        },
        "thread_id": str(thread_id),
    }


async def _register_stream_chat_data(
    *,
    data_collection: Any,
    session_id: UUID | None,
    user_query: str,
    conversation_id: UUID,
    answer_content: str,
    sources: Any,
) -> Any:
    _, message_id = await data_collection.register_chat_data(
        session_id=session_id,
        user_query=user_query,
        conversation_id=conversation_id,
        answer_content=answer_content,
        sources=sources,
    )
    return message_id


async def _stream_agent_response(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    body: models.AgentContext,
    chatfactory: Any,
    sp: SearchService,
    background_tasks: BackgroundTasks,
    data_collection: Any,
    session_id: UUID | None,
    thread_id: UUID,
    trace_context: models.TraceContext | None = None,
    owner_user_id: UUID | None = None,
    on_failure: Callable[[], Awaitable[None]] | None = None,
    impact_attribution: ImpactAttribution | None = None,
) -> AsyncGenerator[str, None]:
    """
    `on_failure` runs when the agent fails before streaming any content: the
    guest got nothing, so the quota counted for the request is given back.
    """
    final_content = ""
    docs = None
    has_streamed_content = False

    stream = _stream_agent_with_memory(
        db_uri=db_uri,
        async_dict_row_factory=async_dict_row_factory,
        chatfactory=chatfactory,
        body=body,
        sp=sp,
        background_tasks=background_tasks,
        thread_id=thread_id,
        trace_context=trace_context,
        owner_user_id=owner_user_id,
        impact_attribution=impact_attribution,
    )

    try:
        async for chunk in stream:
            if chunk.get("status") == "docs_final":
                docs = chunk.get("docs")
                continue
            final_content, docs = _update_agent_stream_state(chunk, final_content, docs)
            if chunk.get("status") == "streaming" and chunk.get("content"):
                has_streamed_content = True
            try:
                yield _format_sse_event(_serialize_agent_stream_chunk(chunk))
            except Exception as e:
                logger.error("Error while yielding chunk: %s", describe_error(e))
    except Exception as e:
        # The response has already started, so an HTTP error can no longer be
        # sent: close the stream with an error event the client can display.
        logger.error(
            "Agent stream failed thread_id=%s error=%s",
            thread_id,
            describe_error(e),
        )
        if on_failure and not has_streamed_content:
            await on_failure()
        yield _format_sse_event(json.dumps(_build_stream_error_payload(thread_id)))
        return

    # the same check as the agent's (_ValidateCitations), on the streamed text
    streamed_content = final_content
    validation = validate_citations(final_content, docs)
    final_content = validation.text

    final_payload = _build_final_stream_payload(
        final_content=final_content,
        streamed_content=streamed_content,
        has_streamed_content=has_streamed_content,
        docs=docs,
        thread_id=thread_id,
        citations_removed=validation.removed,
    )

    try:
        message_id = await _register_stream_chat_data(
            data_collection=data_collection,
            session_id=session_id,
            user_query=cast(str, body.query),
            conversation_id=thread_id,
            answer_content=final_content,
            sources=docs,
        )
        final_payload = {**final_payload, "message_id": message_id}
    except Exception as e:
        logger.error("Error while registering chat data: %s", describe_error(e))

    yield _format_sse_event(json.dumps(jsonable_encoder(final_payload)))
