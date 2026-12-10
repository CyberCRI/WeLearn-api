"""
FIX01, corrected-history persistence: the answer stored in the thread's
checkpoint is the validated answer the user was shown, so reloading the
conversation and the agent's later turns see it instead of the raw answer.

These tests run the real agent graph (`create_agent`, its middleware, the
search tool, LangGraph's checkpointing) with a scripted chat model in place of
Mistral and an in-memory checkpointer in place of Postgres. The checkpoint
logic (message replacement, owner metadata) is LangGraph's own, so it is
exercised for real; only the Postgres storage and the model are substituted.
"""

import json
import re
import unittest
import uuid
from contextlib import asynccontextmanager
from typing import Any, Iterator
from unittest import mock

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver

from src.app.chat.api import router as chat_router
from src.app.chat.services import chat_utils
from src.app.chat.services.abst_chat import AbstractChat
from src.app.chat.services.helpers import validate_citations
from src.app.chat.services.thread_access import OWNER_METADATA_KEY, ensure_thread_access
from src.app.shared.domain.documents import EnhancedDocumentSlice
from src.app.shared.domain.exceptions import ThreadNotFoundError

TOOL = "get_resources_about_sustainability"
GOOD_URL = "https://example.org/water"
FAKE_URL = "https://invented.example/report"
# messages sent to the model, one list per call (a pydantic field would be
# copied per model instance, and the agent builds its own instance)
SEEN: list[list[str]] = []


def _doc(url: str = GOOD_URL, title: str = "Clean water report") -> Any:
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
            "document_title": title,
            "document_url": url,
            "slice_content": "Access to clean water improved.",
            "slice_sdg": 6,
        },
    )


def _tool_call(query: str = "clean water", preamble: str = "") -> AIMessage:
    """A search tool call; `preamble` is text the model writes before it."""
    return AIMessage(
        content=preamble,
        tool_calls=[{"name": TOOL, "args": {"rag_query": query}, "id": "call_1"}],
    )


class ScriptedModel(GenericFakeChatModel):
    """Answers with the scripted messages, in order, and records what it was
    sent. Streams like Mistral: a tool call in one chunk with finish_reason
    `tool_calls`, text in word chunks."""

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ARG002
        return self

    def _record(self, messages: list[BaseMessage]) -> None:
        SEEN.append([str(m.content) for m in messages])

    def _generate(
        self, messages, stop=None, run_manager=None, **kwargs
    ):  # noqa: ANN001
        self._record(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs  # noqa: ANN001
    ) -> Iterator[ChatGenerationChunk]:
        self._record(messages)
        message = next(self.messages)
        if message.tool_calls:
            if message.content:
                # text before the tool call, as Mistral sometimes writes
                pre = AIMessageChunk(content=str(message.content))
                if run_manager:
                    run_manager.on_llm_new_token(
                        str(message.content), chunk=ChatGenerationChunk(message=pre)
                    )
                yield ChatGenerationChunk(message=pre)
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
            return
        parts = re.split(r"(\s)", str(message.content))
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            chunk = AIMessageChunk(
                content=part,
                response_metadata={"finish_reason": "stop"} if last else {},
                chunk_position="last" if last else None,
            )
            if run_manager:
                run_manager.on_llm_new_token(
                    part, chunk=ChatGenerationChunk(message=chunk)
                )
            yield ChatGenerationChunk(message=chunk)


class _AgentHarness(unittest.IsolatedAsyncioTestCase):
    """A real AbstractChat on an in-memory checkpointer, with a scripted model
    and a search service returning `self.docs`."""

    def setUp(self):
        self.memory = InMemorySaver()
        self.owner = uuid.uuid4()
        self.thread_id = uuid.uuid4()
        self.docs = [_doc()]
        SEEN.clear()
        self.script: list[AIMessage] = []

        def build_model(**kwargs):  # noqa: ARG001
            return ScriptedModel(messages=iter(self.script))

        patches = [
            mock.patch(
                "src.app.chat.services.abst_chat.ChatMistralAI",
                side_effect=build_model,
            ),
            mock.patch(
                "src.app.chat.services.agent.resolve_corpora",
                new=mock.AsyncMock(return_value=None),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        self.sp = mock.Mock()
        self.sp.search_handler = mock.AsyncMock(side_effect=lambda **kw: self.docs)
        self.chat = AbstractChat()

    async def ask(self, query: str):
        return await self.chat.agent_message(
            query=query,
            memory=self.memory,
            thread_id=self.thread_id,
            sp=self.sp,
            background_tasks=mock.Mock(),
            owner_user_id=self.owner,
        )

    async def history(self) -> list[dict[str, str]]:
        # what the history endpoint returns on reload, from a fresh service.
        # It also returns the model's tool-call message as an empty assistant
        # entry (behaviour unchanged by FIX01), left out here.
        history = await AbstractChat().agent_get_history(self.thread_id, self.memory)
        return [m for m in history if m["content"]]

    async def latest_metadata(self) -> dict:
        tup = await self.memory.aget_tuple(
            {"configurable": {"thread_id": str(self.thread_id)}}
        )
        return dict(tup.metadata)


class TestNonStreamingPersistence(_AgentHarness):
    """`POST /qna/chat/agent`: router `_validated_answer` on the real graph."""

    async def _turn(self, query: str):
        res = await self.ask(query)
        return await chat_router._validated_answer(
            res, query, self.thread_id, self.chat, self.memory
        )

    async def test_invalid_citation_is_replaced_in_history_and_next_turn(self):
        self.script = [
            _tool_call(),
            AIMessage(
                content=(
                    f"Water access improved [[Doc 1]]({GOOD_URL}). "
                    f"Also see [[Doc 1]]({FAKE_URL})."
                )
            ),
            AIMessage(content="Here are three actions."),
        ]

        content, docs = await self._turn("Is water access improving?")

        self.assertNotIn(FAKE_URL, content)
        self.assertIn(f"[[Doc 1]]({GOOD_URL})", content)
        self.assertEqual(len(docs), 1)

        # reload: the stored answer is the one the user saw
        history = await self.history()
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])
        self.assertEqual(history[-1]["content"], content)

        # follow-up: the model is sent the validated answer, not the raw one
        await self._turn("Give me three actions")
        sent = "\n".join(SEEN[-1])
        self.assertIn(content, sent)
        self.assertNotIn(FAKE_URL, sent)
        self.assertEqual(
            [m["role"] for m in await self.history()],
            ["user", "assistant", "user", "assistant"],
        )

    async def test_owner_and_thread_access_survive_the_update(self):
        self.script = [
            _tool_call(),
            AIMessage(content=f"Claim [[Doc 1]]({FAKE_URL})."),
        ]

        await self._turn("q")

        metadata = await self.latest_metadata()
        self.assertEqual(metadata.get("source"), "update")
        self.assertEqual(metadata.get(OWNER_METADATA_KEY), str(self.owner))
        await ensure_thread_access(self.memory, self.thread_id, self.owner)
        with self.assertRaises(ThreadNotFoundError):
            await ensure_thread_access(self.memory, self.thread_id, uuid.uuid4())

        # the run is finished: nothing left to execute on the thread
        state = await self.chat.agent_executor.aget_state(
            {"configurable": {"thread_id": self.thread_id}}
        )
        self.assertEqual(state.next, ())

    async def test_valid_citations_leave_the_checkpoint_untouched(self):
        answer = f"Water access improved [[Doc 1]]({GOOD_URL})."
        self.script = [_tool_call(), AIMessage(content=answer)]

        content, _ = await self._turn("q")

        self.assertEqual(content, answer)
        self.assertNotEqual((await self.latest_metadata()).get("source"), "update")
        self.assertEqual((await self.history())[-1]["content"], answer)

    async def test_bare_marker_is_linked_in_history(self):
        self.script = [
            _tool_call(),
            AIMessage(content="Water access improved [Doc 1]."),
        ]

        content, _ = await self._turn("q")

        self.assertEqual(content, f"Water access improved [[Doc 1]]({GOOD_URL}).")
        self.assertEqual((await self.history())[-1]["content"], content)

    async def test_turn_without_documents_strips_citations_in_history(self):
        self.docs = []
        self.script = [
            _tool_call(),
            AIMessage(content=f"Carbon capture works [[Doc 1]]({FAKE_URL})."),
        ]

        content, docs = await self._turn("q")

        self.assertFalse(docs)
        self.assertIn("_(reference removed)_", content)
        self.assertNotIn("Doc 1", content)
        self.assertNotIn(FAKE_URL, content)
        self.assertEqual((await self.history())[-1]["content"], content)

    async def test_turn_without_tool_call_uses_previous_documents(self):
        self.script = [
            _tool_call(),
            AIMessage(content=f"First [[Doc 1]]({GOOD_URL})."),
            AIMessage(
                content=f"Again [[Doc 1]]({GOOD_URL}) and [[Doc 2]]({FAKE_URL})."
            ),
        ]

        await self._turn("q1")
        content, _ = await self._turn("q2")

        self.assertIn(f"[[Doc 1]]({GOOD_URL})", content)
        self.assertNotIn(FAKE_URL, content)
        history = await self.history()
        self.assertEqual(len(history), 4)
        self.assertEqual(history[1]["content"], f"First [[Doc 1]]({GOOD_URL}).")
        self.assertEqual(history[-1]["content"], content)

    async def test_without_checkpointer_nothing_is_persisted(self):
        chatfactory = mock.Mock()
        chatfactory.agent_store_validated_answer = mock.AsyncMock()
        res = {"messages": [AIMessage(content=f"x [[Doc 1]]({FAKE_URL}).")]}

        content, _ = await chat_router._validated_answer(
            res, "q", self.thread_id, chatfactory, None
        )

        self.assertNotIn(FAKE_URL, content)
        chatfactory.agent_store_validated_answer.assert_not_called()

    async def test_persistence_failure_still_returns_validated_answer(self):
        chatfactory = mock.Mock()
        chatfactory.agent_store_validated_answer = mock.AsyncMock(
            side_effect=RuntimeError("db down")
        )
        res = {"messages": [AIMessage(content=f"x [[Doc 1]]({FAKE_URL}).")]}

        with self.assertLogs(chat_router.logger.name, level="ERROR"):
            content, _ = await chat_router._validated_answer(
                res, "q", self.thread_id, chatfactory, self.memory
            )

        self.assertNotIn(FAKE_URL, content)


def _validator(docs):
    return lambda text: validate_citations(text, docs, query="why?").text


class TestStoreValidatedAnswerGuard(_AgentHarness):
    async def _last_ai_id(self):
        state = await self.chat.agent_executor.aget_state(
            {"configurable": {"thread_id": self.thread_id}}
        )
        return state.values["messages"][-1].id

    async def test_refuses_when_the_answer_is_not_the_last_message(self):
        self.script = [_tool_call(), AIMessage(content=f"x [[Doc 1]]({FAKE_URL}).")]
        await self.ask("q")

        stored = await self.chat.agent_store_validated_answer(
            self.thread_id, self.memory, ["some-other-id"], _validator(self.docs)
        )

        self.assertFalse(stored)
        self.assertIn(FAKE_URL, (await self.history())[-1]["content"])

    async def test_refuses_when_a_new_turn_started_meanwhile(self):
        # another request on the thread appended its question after the answer
        self.script = [_tool_call(), AIMessage(content=f"x [[Doc 1]]({FAKE_URL}).")]
        await self.ask("q")
        answer_id = await self._last_ai_id()
        await self.chat.agent_executor.aupdate_state(
            {"configurable": {"thread_id": self.thread_id}},
            {"messages": [HumanMessage(content="next question")]},
            as_node="model",
        )

        stored = await self.chat.agent_store_validated_answer(
            self.thread_id, self.memory, [answer_id], _validator(self.docs)
        )

        self.assertFalse(stored)
        history = await self.history()
        self.assertEqual(history[-1]["content"], "next question")
        self.assertIn(FAKE_URL, history[-2]["content"])  # untouched, not appended

    async def test_refuses_on_empty_thread_and_without_ids(self):
        for ids in (["x"], []):
            stored = await self.chat.agent_store_validated_answer(
                self.thread_id, self.memory, ids, _validator(self.docs)
            )
            self.assertFalse(stored)

    async def test_works_with_a_checkpointer_other_than_the_cached_one(self):
        # the streaming route writes on a new connection after the stream's
        # connection is closed: the cached graph must not be used as is
        self.script = [_tool_call(), AIMessage(content=f"x [[Doc 1]]({FAKE_URL}).")]
        await self.ask("q")
        answer_id = await self._last_ai_id()
        other_service = AbstractChat()
        await other_service._create_agent(memory=InMemorySaver())

        stored = await other_service.agent_store_validated_answer(
            self.thread_id, self.memory, [answer_id], _validator(self.docs)
        )

        self.assertTrue(stored)
        self.assertNotIn(FAKE_URL, (await self.history())[-1]["content"])

    async def test_concurrent_write_between_check_and_update_is_logged(self):
        self.script = [_tool_call(), AIMessage(content=f"x [[Doc 1]]({FAKE_URL}).")]
        await self.ask("q")
        answer_id = await self._last_ai_id()
        graph_class = type(self.chat.agent_executor)
        original_update = graph_class.aupdate_state
        injected = []

        async def update_with_concurrent_write(graph, config, values, **kwargs):
            if not injected:
                injected.append(True)
                # another writer touches the thread just before our update
                await original_update(
                    graph,
                    {"configurable": {"thread_id": self.thread_id}},
                    {"messages": []},
                    as_node="model",
                )
            return await original_update(graph, config, values, **kwargs)

        with (
            mock.patch.object(
                graph_class, "aupdate_state", new=update_with_concurrent_write
            ),
            self.assertLogs("src.app.chat.services.abst_chat", level="ERROR") as logs,
        ):
            await self.chat.agent_store_validated_answer(
                self.thread_id, self.memory, [answer_id], _validator(self.docs)
            )

        self.assertIn("concurrent write", " ".join(logs.output))


class TestStreamingPersistence(_AgentHarness):
    """`POST /qna/stream`: `_stream_agent_response` end to end on the real graph,
    with the Postgres connection and saver replaced by the in-memory one."""

    def setUp(self):
        super().setUp()

        @asynccontextmanager
        async def memory_ctx(*args, **kwargs):  # noqa: ARG001
            yield self.memory

        patches = [
            mock.patch(
                "src.app.chat.services.chat_utils.AsyncPostgresSaver",
                return_value=self.memory,
            ),
            mock.patch("psycopg.AsyncConnection.connect", new_callable=mock.AsyncMock),
            mock.patch.object(chat_utils, "_agent_memory", side_effect=memory_ctx),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.data_collection = mock.Mock()
        self.data_collection.register_chat_data = mock.AsyncMock(
            return_value=(None, uuid.uuid4())
        )

    def _stream(self, query: str):
        return chat_utils._stream_agent_response(
            db_uri="postgresql://test",
            async_dict_row_factory=mock.Mock(),
            body=mock.Mock(query=query, corpora=None, sdg_filter=None),
            chatfactory=self.chat,
            sp=self.sp,
            background_tasks=mock.Mock(),
            data_collection=self.data_collection,
            session_id=None,
            thread_id=self.thread_id,
            owner_user_id=self.owner,
        )

    @staticmethod
    def _payload(event: str) -> dict:
        return json.loads(
            "".join(line[len("data: ") :] for line in event.splitlines() if line)
        )

    async def _run(self, query: str) -> tuple[str, dict]:
        events = [e async for e in self._stream(query)]
        streamed = "".join(
            p.get("content") or ""
            for p in map(self._payload, events[:-1])
            if p.get("status") == "streaming"
        )
        return streamed, self._payload(events[-1])

    async def test_streamed_answer_is_corrected_in_history_and_next_turn(self):
        raw = f"Water access improved [[Doc 1]]({GOOD_URL}). See [[Doc 1]]({FAKE_URL})."
        self.script = [_tool_call(), AIMessage(content=raw), AIMessage(content="Ok.")]

        streamed, final = await self._run("Is water access improving?")

        self.assertEqual(streamed, raw)  # the user first sees the raw stream
        corrected = final["final_content"]  # then the client replaces it
        self.assertNotIn(FAKE_URL, corrected)
        self.assertIn(f"[[Doc 1]]({GOOD_URL})", corrected)
        _, kwargs = self.data_collection.register_chat_data.call_args
        self.assertEqual(kwargs["answer_content"], corrected)

        history = await self.history()
        self.assertEqual(history[-1]["content"], corrected)
        self.assertEqual(
            (await self.latest_metadata()).get(OWNER_METADATA_KEY), str(self.owner)
        )

        _, final2 = await self._run("And then?")
        self.assertEqual(final2["status"], "stop")
        sent = "\n".join(SEEN[-1])
        self.assertIn(corrected, sent)
        self.assertNotIn(FAKE_URL, sent)

    async def test_streamed_valid_answer_is_not_rewritten(self):
        answer = f"Water access improved [[Doc 1]]({GOOD_URL})."
        self.script = [_tool_call(), AIMessage(content=answer)]

        _, final = await self._run("q")

        self.assertNotIn("final_content", final)
        self.assertNotEqual((await self.latest_metadata()).get("source"), "update")
        self.assertEqual((await self.history())[-1]["content"], answer)

    async def test_streamed_turn_without_documents_is_corrected(self):
        self.docs = []
        self.script = [
            _tool_call(),
            AIMessage(content=f"Carbon capture works [[Doc 1]]({FAKE_URL})."),
        ]

        _, final = await self._run("q")

        corrected = final["final_content"]
        self.assertNotIn(FAKE_URL, corrected)
        self.assertEqual((await self.history())[-1]["content"], corrected)

    async def test_stream_error_persists_nothing(self):
        self.script = [_tool_call()]  # the model then has nothing left: it fails

        with mock.patch.object(
            self.chat, "agent_store_validated_answer", new=mock.AsyncMock()
        ) as replace:
            events = [e async for e in self._stream("q")]

        self.assertEqual(self._payload(events[-1])["status"], "error")
        replace.assert_not_called()
        self.data_collection.register_chat_data.assert_not_called()

    async def test_interrupted_stream_persists_nothing(self):
        # the client disconnects while the answer is still streaming
        self.script = [
            _tool_call(),
            AIMessage(content=f"Long answer [[Doc 1]]({FAKE_URL})."),
        ]

        with mock.patch.object(
            self.chat, "agent_store_validated_answer", new=mock.AsyncMock()
        ) as replace:
            stream = self._stream("q")
            async for event in stream:
                if self._payload(event).get("status") == "streaming":
                    break
            await stream.aclose()

        replace.assert_not_called()
        self.data_collection.register_chat_data.assert_not_called()

    async def test_persistence_failure_does_not_affect_the_answer_sent(self):
        raw = f"Claim [[Doc 1]]({FAKE_URL})."
        self.script = [_tool_call(), AIMessage(content=raw)]

        with mock.patch.object(
            self.chat,
            "agent_store_validated_answer",
            new=mock.AsyncMock(side_effect=RuntimeError("db down")),
        ):
            with self.assertLogs(chat_utils.logger.name, level="ERROR"):
                _, final = await self._run("q")

        self.assertEqual(final["status"], "stop")
        self.assertNotIn(FAKE_URL, final["final_content"])
        self.data_collection.register_chat_data.assert_called_once()
        # documented limitation: the stored history keeps the raw answer then
        self.assertEqual((await self.history())[-1]["content"], raw)


class TestA1ReviewReproductions(TestStreamingPersistence):
    """The two cases the independent review reproduced (A1): text streamed
    outside the final answer must not prevent storing the validated answer."""

    async def test_text_before_the_tool_call_streaming(self):
        raw = f"Claim [[Doc 1]]({FAKE_URL})."
        self.script = [
            _tool_call(preamble="Je cherche des ressources. "),
            AIMessage(content=raw),
            AIMessage(content="Suite."),
        ]

        streamed, final = await self._run("Que dit la science ?")

        self.assertEqual(streamed, "Je cherche des ressources. " + raw)
        shown = final["final_content"]
        self.assertNotIn(FAKE_URL, shown)
        history = await self.history()
        self.assertEqual(
            [m["content"] for m in history[1:]],
            ["Je cherche des ressources. ", history[-1]["content"]],
        )
        # the stored answer is exactly the validated answer the user was shown
        self.assertEqual(
            "".join(m["content"] for m in history[1:]).split("\n\n_Note")[0],
            shown.split("\n\n_Note")[0],
        )
        self.assertNotIn(FAKE_URL, history[-1]["content"])

        await self._run("Et ensuite ?")
        sent = "\n".join(SEEN[-1])
        self.assertNotIn(FAKE_URL, sent)

    async def test_text_before_the_tool_call_non_streaming(self):
        self.script = [
            _tool_call(preamble="Let me search. "),
            AIMessage(content=f"Claim [[Doc 1]]({FAKE_URL})."),
        ]
        res = await self.ask("q")

        content, _ = await chat_router._validated_answer(
            res, "q", self.thread_id, self.chat, self.memory
        )

        self.assertNotIn(FAKE_URL, content)
        self.assertEqual((await self.history())[-1]["content"], content)

    def _summarize_after_five_messages(self):
        return mock.patch(
            "src.app.chat.services.abst_chat.SummarizationMiddleware",
            side_effect=lambda model, trigger, **kw: SummarizationMiddleware(
                model=model, trigger=("messages", 5), keep=("messages", 2)
            ),
        )

    async def test_turn_with_long_conversation_summary_streaming(self):
        raw3 = f"Third [[Doc 1]]({FAKE_URL})."
        self.script = [
            AIMessage(content="First answer."),
            AIMessage(content="Second."),
            AIMessage(content="SUMMARY TEXT."),  # the summary model's output
            AIMessage(content=raw3),
            AIMessage(content="Fourth."),
        ]
        with self._summarize_after_five_messages():
            self.chat = AbstractChat()
            await self._run("q1")
            await self._run("q2")
            _, final = await self._run("q3")

            history = await self.history()
            self.assertTrue(history[0]["content"].startswith("Here is a summary"))
            self.assertTrue(
                history[-1]["content"].startswith("Third _(reference removed)_.")
            )
            # the screen shows the stored answer, preceded by the summary text
            # that is streamed to the student (separate pre-existing issue,
            # not fixed in FIX01)
            self.assertTrue(final["final_content"].endswith(history[-1]["content"]))
            self.assertTrue(final["final_content"].startswith("SUMMARY TEXT."))
            self.assertNotIn(FAKE_URL, final["final_content"])
            self.assertEqual(
                (await self.latest_metadata()).get(OWNER_METADATA_KEY), str(self.owner)
            )

            await self._run("q4")
            self.assertNotIn(FAKE_URL, "\n".join(SEEN[-1]))

    async def test_turn_with_long_conversation_summary_non_streaming(self):
        self.script = [
            AIMessage(content="First answer."),
            AIMessage(content="Second."),
            AIMessage(content="SUMMARY TEXT."),
            AIMessage(content=f"Third [[Doc 1]]({FAKE_URL})."),
        ]
        with self._summarize_after_five_messages():
            self.chat = AbstractChat()
            for query in ("q1", "q2"):
                await self.ask(query)
            res = await self.ask("q3")
            content, _ = await chat_router._validated_answer(
                res, "q3", self.thread_id, self.chat, self.memory
            )

        self.assertTrue(content.startswith("Third _(reference removed)_."))
        self.assertEqual((await self.history())[-1]["content"], content)


class TestHistoryListContent(unittest.IsolatedAsyncioTestCase):
    """Found in the live A/B run: Mistral returned an assistant message as a
    list of content blocks; agent_get_history passed it through and the
    history endpoint failed response validation (HTTP 422) on reload.
    Pre-existing on main, independent of FIX01/FIX02."""

    async def test_list_content_is_returned_as_text(self):
        state = mock.Mock()
        state.values = {
            "messages": [
                HumanMessage(content="Bonjour"),
                AIMessage(
                    content=[{"type": "text", "text": "Voici "}, "une synthèse."]
                ),
            ]
        }
        agent = mock.Mock()
        agent.aget_state = mock.AsyncMock(return_value=state)
        chat = AbstractChat()
        with mock.patch.object(
            chat, "_create_agent", new=mock.AsyncMock(return_value=agent)
        ):
            history = await chat.agent_get_history(uuid.uuid4(), mock.Mock())

        self.assertEqual(
            history,
            [
                {"role": "user", "content": "Bonjour"},
                {"role": "assistant", "content": "Voici une synthèse."},
            ],
        )
        self.assertTrue(all(isinstance(m["content"], str) for m in history))


if __name__ == "__main__":
    unittest.main()
