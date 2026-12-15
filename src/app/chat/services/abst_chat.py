"""
The chat agent: a LangChain agent on ChatMistralAI with the WeLearn search tool,
its middleware, and the reading of a thread's stored conversation.
"""

import uuid
from abc import ABC
from typing import Any, AsyncIterable, List, Optional, TypedDict, cast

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
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # type: ignore
from langgraph.graph.message import REMOVE_ALL_MESSAGES  # type: ignore

from src.app.chat.domain.models import ChatHistoryMessage
from src.app.chat.services import prompts
from src.app.chat.services.agent import get_resources_about_sustainability
from src.app.chat.services.helpers import (
    CITATIONS_REMOVED_KEY,
    citations_removed,
    latest_tool_docs,
    message_text,
    validate_citations,
)
from src.app.chat.services.thread_access import OWNER_METADATA_KEY
from src.app.search.services.search import SearchService
from src.app.shared.infra.llm_impact import ImpactTrackedChatMistralAI as ChatMistralAI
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

    The reminder goes in its own system message just before the latest user
    message rather than at the end of the user's text: appended to the user's
    words, some models take it as the question and answer the reminder itself.
    It only changes the request sent to the model, never the checkpoint.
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


class _ValidateCitations(AgentMiddleware):
    """Keeps only the citations of the answer that point to a document the
    model was given (`validate_citations`), in the stored conversation itself.

    Runs after the model's final answer of a turn (no tool call) and replaces
    the turn's answers, same message ids, with their checked text: the history
    and the model's next turns see what the user was shown. The number of
    citations removed goes in the message's `response_metadata`.
    """

    def after_model(self, state, runtime):  # noqa: ANN001, ARG002
        messages = state["messages"]
        if not messages:
            return None
        last = messages[-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None

        docs = latest_tool_docs(messages)
        checked = []
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                break
            if not isinstance(message, AIMessage):
                continue
            text = message_text(message.content)
            validation = validate_citations(text, docs)
            if validation.text == text:
                continue
            checked.append(
                message.model_copy(
                    update={
                        "content": validation.text,
                        "response_metadata": {
                            **message.response_metadata,
                            CITATIONS_REMOVED_KEY: validation.removed,
                        },
                    }
                )
            )
        if not checked:
            return None
        logger.info(
            "Citations checked messages_changed=%s citations_removed=%s",
            len(checked),
            sum(m.response_metadata[CITATIONS_REMOVED_KEY] for m in checked),
        )
        return {"messages": checked}

    async def aafter_model(self, state, runtime):  # noqa: ANN001
        return self.after_model(state, runtime)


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
        # stream_mode="messages" yields (message, metadata) tuples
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

        content = message_text(getattr(message, "content", ""))
        if content:
            yield {
                "status": "streaming",
                "step": "generating_answer",
                "content": content,
            }

    async def _create_agent(
        self,
        memory: AsyncPostgresSaver | None = None,
    ):
        """The agent graph, built once per service, bound to this request's
        checkpointer (`memory`)."""
        if self.agent_executor is None:
            self.agent_executor = self._build_agent()
        return self.agent_executor.copy(update={"checkpointer": memory})

    def _build_agent(self):
        settings = get_settings()
        agent_model = ChatMistralAI(
            model_name=settings.MISTRAL_LLM_MODEL_NAME,
            temperature=settings.LLM_TEMPERATURE,
            timeout=settings.CHAT_LLM_TIMEOUT_SECONDS,
        )

        return create_agent(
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
                _ValidateCitations(),
            ],
            system_prompt=prompts.AGENT_SYSTEM_PROMPT,
        )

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
            "component": "chat_agent",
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
    ) -> list[ChatHistoryMessage]:
        agent = await self._create_agent(memory=memory)
        config = RunnableConfig(configurable={"thread_id": thread_id})

        state = await agent.aget_state(config)
        messages = state.values.get("messages", [])

        return [
            ChatHistoryMessage(
                role="user" if m.type == "human" else "assistant",
                # a model can answer with a list of content blocks; the history
                # returns plain text
                content=message_text(m.content),
                citations_removed=citations_removed(m),
            )
            for m in messages
            if m.type in ("human", "ai")
        ]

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


# one service per process: its agent graph is built once, not on every request
_chat_service = AbstractChat()


async def get_chat_service() -> AbstractChat:
    return _chat_service
