import json
import unittest
import uuid
from typing import Iterator
from unittest import mock

from langchain.agents.middleware import ClearToolUsesEdit, SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver

from src.app.chat.domain.models import ChatHistoryMessage
from src.app.chat.services import prompts
from src.app.chat.services.abst_chat import (
    AbstractChat,
    _PersistClearedToolUses,
    _ReinforceHardConstraints,
    _ValidateCitations,
)
from src.app.chat.services.thread_access import OWNER_METADATA_KEY
from src.app.shared.domain.documents import EnhancedDocumentSlice

SEARCH_TOOL = "get_resources_about_sustainability"
GOOD_URL = "https://example.org/water"


def _search_call(call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": SEARCH_TOOL, "args": {"rag_query": "water"}, "id": call_id}
        ],
    )


def _doc(url: str = GOOD_URL) -> EnhancedDocumentSlice:
    return EnhancedDocumentSlice(
        score=0.8,
        id=uuid.uuid4(),
        payload={
            "document_corpus": "test",
            "document_desc": "desc",
            "document_details": {},
            "document_id": uuid.uuid4(),
            "document_lang": "en",
            "document_sdg": [6],
            "document_title": "Clean water report",
            "document_url": url,
            "slice_content": "Access to clean water improved.",
            "slice_sdg": 6,
        },
    )


class _ScriptedModel(GenericFakeChatModel):
    """Answers with the scripted messages in order; streams a tool call in one
    chunk, as Mistral does (the fake model only streams text)."""

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ARG002
        return self

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs  # noqa: ANN001
    ) -> Iterator[ChatGenerationChunk]:
        message = next(self.messages)
        if not message.tool_calls:
            self.messages = iter([message, *self.messages])
            yield from super()._stream(messages, stop, run_manager, **kwargs)
            return
        call = message.tool_calls[0]
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": call["name"],
                        "args": json.dumps(call["args"]),
                        "id": call["id"],
                        "index": 0,
                    }
                ],
                response_metadata={"finish_reason": "tool_calls"},
                chunk_position="last",
            )
        )


class TestAbstractChat(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.chat = AbstractChat()

    @mock.patch("src.app.chat.services.abst_chat.ChatMistralAI")
    @mock.patch("src.app.chat.services.abst_chat.get_settings")
    @mock.patch("src.app.chat.services.abst_chat.create_agent")
    async def test_create_agent_builds_the_graph_once_and_binds_each_memory(
        self, mock_create_agent, *mocks
    ):
        graph = mock_create_agent.return_value
        first, second = mock.Mock(), mock.Mock()

        bound_first = await self.chat._create_agent(memory=first)
        bound_second = await self.chat._create_agent(memory=second)

        mock_create_agent.assert_called_once()
        self.assertNotIn("checkpointer", mock_create_agent.call_args.kwargs)
        self.assertEqual(
            graph.copy.call_args_list,
            [
                mock.call(update={"checkpointer": first}),
                mock.call(update={"checkpointer": second}),
            ],
        )
        self.assertIs(bound_first, graph.copy.return_value)
        self.assertIs(bound_second, graph.copy.return_value)

    @mock.patch("src.app.chat.services.abst_chat.ChatMistralAI")
    @mock.patch("src.app.chat.services.abst_chat.get_settings")
    @mock.patch("src.app.chat.services.abst_chat.create_agent")
    async def test_create_agent_adds_middleware_in_order(
        self, mock_create_agent, mock_get_settings, mock_chat_mistral_ai
    ):
        mocked_model = mock.Mock()
        mocked_model._llm_type = "mistral-chat"  # noqa: SLF001
        mock_chat_mistral_ai.return_value = mocked_model
        mock_create_agent.return_value = mock.Mock()

        await self.chat._create_agent()

        _, model_kwargs = mock_chat_mistral_ai.call_args
        self.assertEqual(
            model_kwargs["timeout"],
            mock_get_settings.return_value.CHAT_LLM_TIMEOUT_SECONDS,
        )
        _, kwargs = mock_create_agent.call_args
        middleware = kwargs["middleware"]
        self.assertEqual(len(middleware), 4)

        clear_uses, summarization, reinforcement, citations = middleware

        self.assertIsInstance(clear_uses, _PersistClearedToolUses)
        edit = clear_uses._edit
        self.assertIsInstance(edit, ClearToolUsesEdit)
        self.assertEqual(edit.keep, 1)
        self.assertEqual(edit.trigger, 0)
        self.assertEqual(edit.clear_at_least, 0)

        self.assertIsInstance(summarization, SummarizationMiddleware)
        self.assertEqual(summarization.trigger, ("tokens", 32000))

        self.assertIsInstance(reinforcement, _ReinforceHardConstraints)
        self.assertIsInstance(citations, _ValidateCitations)

    async def test_persist_cleared_tool_uses_evicts_older_results_only(self):
        edit = ClearToolUsesEdit(
            trigger=0, clear_at_least=0, keep=1, placeholder="[cleared]"
        )
        middleware = _PersistClearedToolUses(edit)

        state = {
            "messages": [
                HumanMessage(content="q1"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "1",
                            "name": "get_resources_about_sustainability",
                            "args": {},
                        }
                    ],
                ),
                ToolMessage(
                    content="old result", tool_call_id="1", artifact=[{"id": "old"}]
                ),
                HumanMessage(content="q2"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "2",
                            "name": "get_resources_about_sustainability",
                            "args": {},
                        }
                    ],
                ),
                ToolMessage(
                    content="new result", tool_call_id="2", artifact=[{"id": "new"}]
                ),
            ]
        }

        result = middleware.before_model(state, runtime=mock.Mock())
        new_messages = result["messages"][1:]  # [0] is the RemoveMessage marker

        cleared = next(
            m for m in new_messages if getattr(m, "tool_call_id", None) == "1"
        )
        kept = next(m for m in new_messages if getattr(m, "tool_call_id", None) == "2")

        self.assertEqual(cleared.content, "[cleared]")
        self.assertIsNone(cleared.artifact)
        self.assertEqual(kept.artifact, [{"id": "new"}])

    def test_reinforce_hard_constraints_sends_reminder_as_system_message_before_last_human_message(
        self,
    ):
        middleware = _ReinforceHardConstraints()
        history = [
            HumanMessage(content="hi"),
            AIMessage(content="Hello."),
            HumanMessage(content="hello"),
        ]

        result = middleware._with_reminder(history)

        # the user's own text is untouched and still the last message
        self.assertIsInstance(result[-1], HumanMessage)
        self.assertEqual(result[-1].content, "hello")
        # the reminder is its own system message, right before it
        self.assertIsInstance(result[-2], SystemMessage)
        self.assertEqual(result[-2].content, prompts.AGENT_REMINDER_PROMPT)
        self.assertEqual(len(result), 4)
        # the input list (the persisted state) is not modified
        self.assertEqual(len(history), 3)

    def test_reinforce_hard_constraints_leaves_non_human_last_message_alone(self):
        middleware = _ReinforceHardConstraints()
        messages = [HumanMessage(content="hello"), AIMessage(content="hi")]

        result = middleware._with_reminder(messages)

        self.assertEqual(result[-1].content, "hi")

    async def test_history_returns_block_list_content_as_text(self):
        state = mock.Mock(
            values={
                "messages": [
                    HumanMessage(content="hello"),
                    AIMessage(
                        content=[
                            {"type": "text", "text": "Hi, "},
                            {"type": "text", "text": "how can I help?"},
                        ]
                    ),
                ]
            }
        )
        agent = mock.Mock(aget_state=mock.AsyncMock(return_value=state))

        with mock.patch.object(
            self.chat, "_create_agent", mock.AsyncMock(return_value=agent)
        ):
            history = await self.chat.agent_get_history(mock.Mock(), mock.Mock())

        self.assertEqual(
            history,
            [
                ChatHistoryMessage(role="user", content="hello"),
                ChatHistoryMessage(role="assistant", content="Hi, how can I help?"),
            ],
        )


class TestValidateCitations(unittest.TestCase):
    def setUp(self):
        self.middleware = _ValidateCitations()

    def _after_model(self, messages):  # noqa: ANN001
        return self.middleware.after_model({"messages": messages}, runtime=None)

    def _turn(self, answer: AIMessage):
        return [
            HumanMessage(content="q"),
            _search_call(),
            ToolMessage(content="...", tool_call_id="call_1", artifact=[_doc()]),
            answer,
        ]

    def test_replaces_the_answer_with_its_checked_text(self):
        answer = AIMessage(
            content="Valid [Doc 1]. Invented [[Doc 1]](https://invented.example/r).",
            id="answer-1",
        )

        update = self._after_model(self._turn(answer))

        [checked] = update["messages"]
        self.assertEqual(checked.id, "answer-1")
        self.assertEqual(checked.content, f"Valid [[Doc 1]]({GOOD_URL}). Invented.")
        self.assertEqual(checked.response_metadata["citations_removed"], 1)

    def test_leaves_a_valid_answer_alone(self):
        answer = AIMessage(content=f"Valid [[Doc 1]]({GOOD_URL}).", id="a")
        self.assertIsNone(self._after_model(self._turn(answer)))

    def test_waits_for_the_final_answer(self):
        messages = [HumanMessage(content="q"), _search_call()]
        self.assertIsNone(self._after_model(messages))

    def test_checks_text_written_before_the_search(self):
        preamble = AIMessage(
            content="Searching [[Doc 3]](https://old.example).",
            tool_calls=_search_call().tool_calls,
            id="pre",
        )
        messages = [
            HumanMessage(content="q"),
            preamble,
            ToolMessage(content="...", tool_call_id="call_1", artifact=[_doc()]),
            AIMessage(content="Answer [Doc 1].", id="answer"),
        ]

        update = self._after_model(messages)

        by_id = {m.id: m.content for m in update["messages"]}
        self.assertEqual(by_id["pre"], "Searching.")
        self.assertEqual(by_id["answer"], f"Answer [[Doc 1]]({GOOD_URL}).")

    def test_turn_without_search_uses_the_previous_documents(self):
        messages = self._turn(AIMessage(content="First.", id="a1")) + [
            HumanMessage(content="follow-up"),
            AIMessage(content="Again [Doc 1] and [Doc 2].", id="a2"),
        ]

        [checked] = self._after_model(messages)["messages"]

        self.assertEqual(checked.id, "a2")
        self.assertEqual(checked.content, f"Again [[Doc 1]]({GOOD_URL}).")

    def test_removes_every_citation_when_nothing_was_retrieved(self):
        messages = [
            HumanMessage(content="q"),
            AIMessage(content="CCS works [[Doc 1]](https://iea.example).", id="a"),
        ]

        [checked] = self._after_model(messages)["messages"]

        self.assertEqual(checked.content, "CCS works.")


class TestCitationsInTheStoredConversation(unittest.IsolatedAsyncioTestCase):
    """The real agent graph, with a scripted model and an in-memory
    checkpointer: the conversation stores the checked answer."""

    def setUp(self):
        self.memory = InMemorySaver()
        self.thread_id = uuid.uuid4()
        self.owner = uuid.uuid4()
        self.script = [
            _search_call(),
            AIMessage(
                content=f"Valid [[Doc 1]]({GOOD_URL}). "
                "Invented [[Doc 1]](https://invented.example/r)."
            ),
        ]
        for target, kwargs in (
            (
                "src.app.chat.services.abst_chat.ChatMistralAI",
                {"side_effect": lambda **_: _ScriptedModel(messages=iter(self.script))},
            ),
            (
                "src.app.chat.services.agent.resolve_corpora",
                {"new": mock.AsyncMock(return_value=None)},
            ),
        ):
            patcher = mock.patch(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sp = mock.Mock(search_handler=mock.AsyncMock(return_value=[_doc()]))
        self.chat = AbstractChat()

    async def _ask(self, streamed: bool):
        return await self.chat.agent_message(
            query="How is access to water changing?",
            memory=self.memory,
            thread_id=self.thread_id,
            sp=self.sp,
            background_tasks=mock.Mock(),
            streamed_ans=streamed,
            owner_user_id=self.owner,
        )

    async def _stored_answer(self) -> ChatHistoryMessage:
        history = await AbstractChat().agent_get_history(self.thread_id, self.memory)
        return history[-1]

    async def test_invoked_answer_is_stored_checked(self):
        res = await self._ask(streamed=False)

        expected = f"Valid [[Doc 1]]({GOOD_URL}). Invented."
        self.assertEqual(res["messages"][-1].content, expected)
        stored = await self._stored_answer()
        self.assertEqual(stored.content, expected)
        self.assertEqual(stored.citations_removed, 1)
        checkpoint = await self.memory.aget_tuple(
            {"configurable": {"thread_id": str(self.thread_id)}}
        )
        self.assertEqual(checkpoint.metadata[OWNER_METADATA_KEY], str(self.owner))

    async def test_streamed_answer_is_sent_once_and_stored_checked(self):
        chunks = [chunk async for chunk in await self._ask(streamed=True)]

        streamed = "".join(
            c["content"] for c in chunks if c.get("status") == "streaming"
        )
        self.assertEqual(streamed, self.script[-1].content)
        stored = await self._stored_answer()
        self.assertEqual(stored.content, f"Valid [[Doc 1]]({GOOD_URL}). Invented.")
        self.assertEqual(stored.citations_removed, 1)
