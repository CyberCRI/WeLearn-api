import asyncio
import json
import uuid
from typing import Any, AsyncGenerator, Awaitable, Callable, Sequence, cast
from uuid import UUID

import psycopg
from fastapi import BackgroundTasks
from fastapi.encoders import jsonable_encoder
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import AsyncRowFactory, DictRow

from src.app.chat.domain import models
from src.app.chat.services.helpers import (
    enforce_citation_provenance,
    validate_citations,
)
from src.app.chat.services.thread_access import _agent_memory
from src.app.search.services.search import SearchService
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
    elif status == "stop":
        stop_content = cast(str, chunk.get("content", ""))
        if stop_content:
            final_content = stop_content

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


def _record_streamed_text(chunk: dict[str, Any], model_message_ids: dict) -> bool:
    """
    True when `chunk` streams answer text. The id of a message the model itself
    wrote (graph node `model`) is added to `model_message_ids`, in order, so
    that FIX01 stores the validated text on exactly those messages.
    """
    if chunk.get("status") != "streaming" or not chunk.get("content"):
        return False
    if chunk.get("node") == "model" and chunk.get("message_id"):
        model_message_ids[chunk["message_id"]] = None
    return True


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
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "content": final_content,
        "status": "stop",
        "docs": docs,
        "thread_id": thread_id,
    }

    if has_streamed_content:
        # the client appends every `content` it receives, so the streamed text
        # is not sent again there; when linkification changed it, the whole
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


async def _store_validated_answer(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    chatfactory: Any,
    thread_id: UUID,
    message_ids: Sequence[str],
    docs: Any,
    query: str | None,
) -> bool:
    """The write itself, on its own connection; any error is logged, not raised."""
    try:
        async with _agent_memory(db_uri, async_dict_row_factory) as memory:
            return cast(
                bool,
                await chatfactory.agent_store_validated_answer(
                    thread_id,
                    memory,
                    message_ids,
                    lambda text: validate_citations(text, docs, query=query).text,
                ),
            )
    except Exception as e:
        logger.error(
            "Validated answer not persisted thread_id=%s error=%s",
            thread_id,
            describe_error(e),
        )
        return False


async def _persist_validated_answer(
    *,
    db_uri: str,
    async_dict_row_factory: AsyncRowFactory[DictRow],
    chatfactory: Any,
    thread_id: UUID,
    message_ids: Sequence[str],
    docs: Any,
    query: str | None,
    changed: bool,
) -> bool:
    """
    FIX01: store the validated text of this turn's model messages in the
    thread's checkpoint, so history and later turns see what the user saw.

    Runs only when validation changed the answer (`changed`), on its own
    connection (the stream's connection is closed by then). The stored
    messages are validated from their own stored text, with the documents of
    this turn, so the result does not depend on what else was streamed.

    The write is shielded: if the client disconnects while it runs, it still
    completes instead of being cut in the middle. A failure is logged and does
    not affect the answer already sent: the user still gets the validated text,
    only the stored history keeps the raw one.
    """
    if not changed or not message_ids:
        return False
    write = asyncio.ensure_future(
        _store_validated_answer(
            db_uri=db_uri,
            async_dict_row_factory=async_dict_row_factory,
            chatfactory=chatfactory,
            thread_id=thread_id,
            message_ids=message_ids,
            docs=docs,
            query=query,
        )
    )
    return await asyncio.shield(write)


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
) -> AsyncGenerator[str, None]:
    """
    `on_failure` runs when the agent fails before streaming any content: the
    guest got nothing, so the quota counted for the request is given back.
    """
    final_content = ""
    docs = None
    has_streamed_content = False
    # ids of the messages the model itself streamed this turn, in order
    model_message_ids: dict[str, None] = {}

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
    )

    try:
        async for chunk in stream:
            if chunk.get("status") == "docs_final":
                docs = chunk.get("docs")
                continue
            final_content, docs = _update_agent_stream_state(chunk, final_content, docs)
            if _record_streamed_text(chunk, model_message_ids):
                has_streamed_content = True
            if chunk.get("status") == "stop":
                continue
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

    streamed_content = final_content
    # FIX01: keep only citations that point to documents the model was given
    final_content = enforce_citation_provenance(
        final_content, docs, body.query, thread_id
    )
    # stored before the final event goes out, so a client that disconnects
    # once it has the answer still finds the validated text in its history
    await _persist_validated_answer(
        db_uri=db_uri,
        async_dict_row_factory=async_dict_row_factory,
        chatfactory=chatfactory,
        thread_id=thread_id,
        message_ids=list(model_message_ids),
        docs=docs,
        query=body.query,
        changed=final_content != streamed_content,
    )

    final_payload = _build_final_stream_payload(
        final_content=final_content,
        streamed_content=streamed_content,
        has_streamed_content=has_streamed_content,
        docs=docs,
        thread_id=thread_id,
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
