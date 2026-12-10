"""
abst_chat.py

This module defines the abstract base class for chat services and its concrete implementations for different chat providers.
It also includes a factory class to create instances of these chat services based on the specified type.

Classes:
    AbstractChat: An abstract base class for chat services.
    Open_Chat: A concrete implementation of AbstractChat for OpenAI.
    Mistral_Chat: A concrete implementation of AbstractChat for Mistral.
    Azure_Chat: A concrete implementation of AbstractChat for Azure.
    ChatFactory: A factory class to create instances of chat services.

Functions:
    create_chat: Creates an instance of a chat service based on the specified type and model.
"""

import uuid
from abc import ABC
from typing import (
    Any,
    AsyncIterable,
    Callable,
    List,
    Optional,
    Sequence,
    TypedDict,
    cast,
)

from fastapi import BackgroundTasks
from langchain.agents import create_agent  # type: ignore
from langchain.agents.middleware import (  # type: ignore
    ClearToolUsesEdit,
    SummarizationMiddleware,
)
from langchain.agents.middleware.types import AgentMiddleware  # type: ignore
from langchain.messages import HumanMessage  # type: ignore
from langchain_core.messages import (  # type: ignore
    AIMessage,
    BaseMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.messages.utils import count_tokens_approximately  # type: ignore
from langchain_core.runnables import RunnableConfig  # type: ignore
from langchain_mistralai import ChatMistralAI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # type: ignore
from langgraph.graph.message import REMOVE_ALL_MESSAGES  # type: ignore

import src.app.chat.services.mistral_stream_fix  # noqa: F401  DeepSeek streamed tool calls (see module)
from src.app.chat.services import prompts
from src.app.chat.services.agent import get_resources_about_sustainability
from src.app.chat.services.helpers import latest_tool_docs
from src.app.chat.services.thread_access import OWNER_METADATA_KEY
from src.app.search.services.search import SearchService
from src.app.shared.infra.tracing import TraceComponent
from src.app.shared.utils.db_errors import describe_error
from src.app.shared.utils.dependencies import get_settings
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)


class _PersistClearedToolUses(AgentMiddleware):
    """Applies a `ClearToolUsesEdit` permanently to the checkpointed state.

    `ContextEditingMiddleware` (the built-in `wrap_model_call` equivalent) only
    edits a deepcopy for one model call, so old tool results stay in persisted
    state forever and `SummarizationMiddleware` still has to wade through them.
    Running this as a `before_model` hook instead persists the clearing, and
    lets it run before summarization (both are `before_model`, so list order
    is honored) instead of being architecturally stuck after it.
    """

    def __init__(self, edit: ClearToolUsesEdit) -> None:
        super().__init__()
        self._edit = edit

    def before_model(self, state, runtime):  # noqa: ANN001, ARG002
        messages = [m.model_copy() for m in state["messages"]]
        self._edit.apply(messages, count_tokens=count_tokens_approximately)
        return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]}

    async def abefore_model(self, state, runtime):  # noqa: ANN001, ARG002
        return self.before_model(state, runtime)


class _ReinforceHardConstraints(AgentMiddleware):
    """Re-states the full system prompt (condensed) on the latest turn, every
    model call — long conversations dilute the system prompt's influence;
    recency counters that by keeping the rules close to generation time.

    The reminder is sent as a separate system message just before the latest
    user message, not appended to the user's own text: appended to the user
    turn, some models (DeepSeek V4.1 Flash) answer the reminder itself
    ("Understood — I'll follow those instructions") instead of the user. It is
    still applied per model call only, never written to the checkpoint.
    """

    def wrap_model_call(self, request, handler):  # noqa: ANN001
        return handler(request.override(messages=self._with_reminder(request.messages)))

    async def awrap_model_call(self, request, handler):  # noqa: ANN001
        return await handler(
            request.override(messages=self._with_reminder(request.messages))
        )

    @staticmethod
    def _with_reminder(messages):  # noqa: ANN001
        messages = list(messages)
        if messages and isinstance(messages[-1], HumanMessage):
            messages.insert(
                len(messages) - 1, SystemMessage(content=prompts.AGENT_REMINDER_PROMPT)
            )
        return messages


class _AgentInputState(TypedDict):
    messages: list[BaseMessage]


class AbstractChat(ABC):
    """
    An abstract base class for chat services.

    Wraps the LangChain chat agent (ChatMistralAI + search tool).
    """

    def __init__(self):
        self.agent_executor = None

    async def get_agent_chunks(self, stream) -> AsyncIterable[dict[str, Any]]:
        """
        Gets content from streamed response of an agent.

        Args:
            stream (Generator[dict]): The streamed agent response.

        Yields:
            dict[str, Any]: Normalized agent stream payload chunks.
        """
        try:
            async for chunk in stream:
                for part in self._extract_agent_chunk(chunk):
                    yield part
        except Exception as e:
            logger.error("get_agent_chunks api_error=%s", describe_error(e))
            raise

    def _extract_agent_chunk(self, chunk):
        if isinstance(chunk, dict):
            if chunk.get("tools"):
                yield {
                    "status": "processing",
                    "step": "analyzing_resources",
                    "docs": chunk["tools"]["messages"][0].artifact,
                }

            elif chunk.get("model"):
                messages = chunk["model"].get("messages")
                if not messages:
                    logger.debug("agent_stream chunk_skipped=missing_or_empty_messages")
                    return None

                last_message = messages[-1]
                response_metadata = (
                    getattr(last_message, "response_metadata", None) or {}
                )
                finish_reason = response_metadata.get("finish_reason")

                if finish_reason == "tool_calls":
                    yield {
                        "status": "processing",
                        "step": "fetching_resources",
                    }
                else:
                    content = self._extract_text_from_message_content(
                        getattr(last_message, "content", "")
                    )
                    if content:
                        yield {
                            "status": "streaming",
                            "step": "generating_answer",
                            "content": content,
                        }
            return None

        if not (isinstance(chunk, tuple) and len(chunk) == 2):
            logger.debug(
                "agent_stream chunk_skipped=invalid_type type=%s",
                type(chunk).__name__,
            )
            return None

        message, metadata = chunk
        node_name = (
            metadata.get("langgraph_node") if isinstance(metadata, dict) else None
        )

        if node_name == "tools":
            docs = getattr(message, "artifact", None)
            payload: dict[str, Any] = {
                "status": "processing",
                "step": "analyzing_resources",
            }
            if docs is not None:
                payload["docs"] = docs
            yield payload
            return None

        response_metadata = getattr(message, "response_metadata", None) or {}
        finish_reason = response_metadata.get("finish_reason")

        if finish_reason == "tool_calls":
            yield {
                "status": "processing",
                "step": "fetching_resources",
            }
            return None

        content = self._extract_text_from_message_content(
            getattr(message, "content", "")
        )
        if content:
            yield {
                "status": "streaming",
                "step": "generating_answer",
                "content": content,
                # internal (not sent to the client): which message and graph
                # node the text belongs to, so FIX01 can store the validated
                # text on exactly the messages the model wrote this turn
                "message_id": getattr(message, "id", None),
                "node": node_name,
            }

    def _extract_text_from_message_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        text_parts.append(text)
            return "".join(text_parts)

        return ""

    async def _create_agent(
        self,
        memory: AsyncPostgresSaver | None = None,
    ):
        if self.agent_executor:
            return self.agent_executor

        settings = get_settings()
        agent_model = ChatMistralAI(
            model_name=settings.MISTRAL_LLM_MODEL_NAME,
            temperature=settings.LLM_TEMPERATURE,
        )

        self.agent_executor = create_agent(
            model=agent_model,
            tools=[
                get_resources_about_sustainability,
            ],
            middleware=[
                _PersistClearedToolUses(
                    ClearToolUsesEdit(
                        trigger=0,  # no threshold: always enforce `keep`, not a token-overflow safety net
                        clear_at_least=0,  # no minimum reclaim — clear every candidate outside `keep`
                        keep=1,  # only the most recent tool call's results stay visible to the model
                        placeholder=(
                            "[Earlier search results cleared. Call "
                            "get_resources_about_sustainability again if you need "
                            "to cite something from them.]"
                        ),
                    )
                ),
                SummarizationMiddleware(
                    model=agent_model,
                    trigger=("tokens", 32000),
                ),
                _ReinforceHardConstraints(),
            ],
            checkpointer=memory,
            system_prompt=prompts.AGENT_SYSTEM_PROMPT,
        )
        return self.agent_executor

    async def agent_message(
        self,
        query: str,
        memory: AsyncPostgresSaver | None = None,
        thread_id: Optional[uuid.UUID] = None,
        corpora: Optional[tuple[str, ...]] = None,
        sdg_filter: Optional[List[int]] = None,
        sp: SearchService | None = None,
        background_tasks: BackgroundTasks | None = None,
        streamed_ans: bool = False,
        trace_context: Optional[dict[str, Any]] = None,
        owner_user_id: Optional[uuid.UUID] = None,
    ):
        """
        Sends a chat message handled by an agent.

        Args:
            query (str): The user query.
            memory (AsyncPostgresSaver | None): The memory to use for the agent.
            thread_id (uuid.UUID): The thread ID.
            corpora (tuple[str, ...] | None): The corpora to search resources.
            sdg_filter (list[int] | None): The SDG filters to apply to the search.
            sp (SearchService | None): The search service to use for retrieving resources.
            background_tasks (BackgroundTasks | None): The background tasks to use for the search.
            streamed_ans (bool): Whether to stream the answer.
            owner_user_id (uuid.UUID | None): The caller's user, written as the
                thread owner in every checkpoint of this run.

        Returns:
            str: The chat message content.
        """

        agent_executor = await self._create_agent(memory=memory)

        settings = get_settings()

        metadata: dict[str, Any] = {
            "component": TraceComponent.CHAT_AGENT.value,
            "environment": settings.ENV,
            "thread_id": str(thread_id) if thread_id else None,
            "corpora": list(corpora) if corpora else None,
            "sdg_filter": sdg_filter,
        }

        if trace_context:
            metadata.update(trace_context)

        if owner_user_id:
            # run config metadata is copied into the checkpoint metadata
            metadata[OWNER_METADATA_KEY] = str(owner_user_id)

        tags = ["welearn", "chat", "agent"]
        endpoint = metadata.get("endpoint")
        if endpoint:
            tags.append(f"endpoint:{endpoint}")

        config = RunnableConfig(
            tags=tags,
            metadata=metadata,
            configurable={
                "thread_id": thread_id,
                "corpora": corpora,
                "sdg_filter": sdg_filter,
                "sp": sp,
                "background_tasks": background_tasks,
                "tool_called": [False],
            },
        )

        messages: list[BaseMessage] = [HumanMessage(content=query)]
        state: _AgentInputState = {"messages": messages}

        if streamed_ans:
            res = agent_executor.astream(
                input=cast(Any, state), config=config, stream_mode="messages"
            )
            return self.get_agent_chunks(res)

        res = await agent_executor.ainvoke(input=cast(Any, state), config=config)
        return res

    async def agent_get_history(
        self,
        thread_id: uuid.UUID,
        memory: AsyncPostgresSaver,
    ) -> list[dict[str, str]]:
        agent = await self._create_agent(memory=memory)
        config = RunnableConfig(configurable={"thread_id": thread_id})

        state = await agent.aget_state(config)
        messages = state.values.get("messages", [])

        return [
            {
                "role": "user" if m.type == "human" else "assistant",
                # Mistral can return content as a list of blocks; the history
                # response model expects plain text (otherwise HTTP 422).
                "content": self._extract_text_from_message_content(m.content),
            }
            for m in messages
            if m.type in ("human", "ai")
        ]

    async def agent_store_validated_answer(
        self,
        thread_id: uuid.UUID,
        memory: AsyncPostgresSaver,
        message_ids: Sequence[str],
        validate: Callable[[str], str],
    ) -> bool:
        """
        FIX01: store the validated text of this turn's model messages in the
        thread's checkpoint, so that reloading the conversation and later turns
        of the agent see what the user was shown, not the raw answer.

        - `message_ids` are the ids of the messages the model streamed this turn
          (graph node `model`), in order; the last one is the final answer.
        - Identity: nothing is written unless the thread's last message is that
          final answer (an AI message with that id and no tool call). If another
          turn was added meanwhile, the answer is no longer last and is left alone.
        - Each of these stored messages is validated from its own stored text
          with `validate` (deterministic and idempotent), so text streamed
          outside them (a summary, another message) never has to match.
        - Changed messages keep their id, so `add_messages` replaces them in
          place; the update is written as the `model` node, which ends the run
          like the original answer did. The thread owner is copied into the new
          checkpoint's metadata, where `thread_access` reads it.
        - Concurrency: the write is applied to the latest checkpoint. If that is
          not the checkpoint that was checked, another write happened in between;
          this is logged as an error (the write cannot be made atomic here).

        Returns True when a corrected text was written.
        """
        if not message_ids:
            return False
        agent = await self._create_agent(memory=memory)
        # the graph is cached on the instance with the checkpointer of its
        # first call, which may be closed by now: write through `memory`
        agent = agent.copy(update={"checkpointer": memory})
        config = RunnableConfig(configurable={"thread_id": thread_id})

        state = await agent.aget_state(config)
        messages = state.values.get("messages", [])
        last = messages[-1] if messages else None
        if (
            not isinstance(last, AIMessage)
            or last.tool_calls
            or not last.id
            or last.id != message_ids[-1]
        ):
            logger.warning(
                "Validated answer not persisted: the thread's last message is not "
                "this turn's answer. thread_id=%s",
                thread_id,
            )
            return False

        wanted = set(message_ids)
        updates = []
        for message in messages:
            if not isinstance(message, AIMessage) or message.id not in wanted:
                continue
            text = self._extract_text_from_message_content(message.content)
            validated = validate(text)
            if validated != text:
                updates.append(message.model_copy(update={"content": validated}))
        if not updates:
            return False

        owner = (state.metadata or {}).get(OWNER_METADATA_KEY)
        update_config = RunnableConfig(
            configurable={"thread_id": thread_id},
            metadata={OWNER_METADATA_KEY: owner} if owner else {},
        )
        written = await agent.aupdate_state(
            update_config, {"messages": updates}, as_node="model"
        )

        checked_id = (state.config or {}).get("configurable", {}).get("checkpoint_id")
        stored = await memory.aget_tuple(written)
        parent_id = (
            (stored.parent_config or {}).get("configurable", {}).get("checkpoint_id")
            if stored
            else None
        )
        if checked_id and parent_id != checked_id:
            logger.error(
                "Validated answer written over a checkpoint that changed after it "
                "was checked (concurrent write on the thread). thread_id=%s",
                thread_id,
            )
        return True

    async def agent_get_latest_docs(
        self,
        thread_id: uuid.UUID,
        memory: AsyncPostgresSaver,
    ) -> Optional[List[Any]]:
        """
        Falls back to the persisted checkpoint to find the most recent tool
        call's results for a thread — needed when the current turn made no
        new tool call, since nothing streamed during it would otherwise carry
        those docs to the caller.
        """
        agent = await self._create_agent(memory=memory)
        config = RunnableConfig(configurable={"thread_id": thread_id})

        state = await agent.aget_state(config)
        return latest_tool_docs(state.values.get("messages", []))


async def get_chat_service() -> AbstractChat:
    return AbstractChat()
