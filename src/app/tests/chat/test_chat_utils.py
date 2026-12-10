import asyncio
import json
import unittest
import uuid
from contextlib import asynccontextmanager
from unittest import mock

import psycopg

from src.app.chat.services import chat_utils


class TestChatUtils(unittest.TestCase):
    def test_resolve_thread_id_with_value(self):
        test_uuid = uuid.uuid4()
        result = chat_utils._resolve_thread_id(test_uuid)
        self.assertEqual(result, test_uuid)

    def test_resolve_thread_id_without_value(self):
        result = chat_utils._resolve_thread_id(None)
        self.assertIsInstance(result, uuid.UUID)

    def test_update_agent_stream_state_processing(self):
        chunk = {"status": "processing", "docs": ["doc1"]}
        final_content, docs = chat_utils._update_agent_stream_state(chunk, "", None)
        self.assertEqual(docs, ["doc1"])
        self.assertEqual(final_content, "")

    def test_update_agent_stream_state_streaming(self):
        chunk = {"status": "streaming", "content": "new token"}
        final_content, docs = chat_utils._update_agent_stream_state(
            chunk, "old ", "docs"
        )
        self.assertEqual(final_content, "old new token")
        self.assertEqual(docs, "docs")

    def test_update_agent_stream_state_stop(self):
        chunk = {"status": "stop", "content": "final answer"}
        final_content, docs = chat_utils._update_agent_stream_state(
            chunk, "old", "docs"
        )
        self.assertEqual(final_content, "final answer")
        self.assertEqual(docs, "docs")

    def test_update_agent_stream_state_default(self):
        chunk = {"status": "other"}
        final_content, docs = chat_utils._update_agent_stream_state(
            chunk, "old", "docs"
        )
        self.assertEqual(final_content, "old")
        self.assertEqual(docs, "docs")

    def test_serialize_agent_stream_chunk(self):
        chunk = {
            "status": "processing",
            "step": "fetching_resources",
        }
        result = chat_utils._serialize_agent_stream_chunk(chunk)
        self.assertEqual(
            result,
            '{"content": null, "status": "processing", "step": "fetching_resources", "label": null, "docs": null}',
        )

    def test_serialize_agent_stream_chunk_with_docs(self):
        chunk = {
            "status": "processing",
            "step": "analyzing_resources",
            "docs": [{"id": "doc-1"}],
        }
        result = chat_utils._serialize_agent_stream_chunk(chunk)
        self.assertEqual(
            result,
            '{"content": null, "status": "processing", "step": "analyzing_resources", "label": null, "docs": [{"id": "doc-1"}]}',
        )

    def test_format_sse_event(self):
        result = chat_utils._format_sse_event('{"content": "abc"}')
        self.assertEqual(result, 'data: {"content": "abc"}\n\n')


class TestStreamAgentWithMemory(unittest.IsolatedAsyncioTestCase):
    @mock.patch("src.app.chat.services.chat_utils.AsyncPostgresSaver")
    @mock.patch("psycopg.AsyncConnection.connect", new_callable=mock.AsyncMock)
    async def test_skips_state_fetch_when_tool_call_happened_this_turn(
        self, mock_connect, mock_saver
    ):
        async def fake_agent_stream():
            yield {"status": "processing", "docs": [{"id": "fresh-doc"}]}
            yield {"status": "stop", "content": "answer"}

        chatfactory = mock.Mock()
        chatfactory.agent_message = mock.AsyncMock(return_value=fake_agent_stream())
        chatfactory.agent_get_latest_docs = mock.AsyncMock()

        chunks = [
            chunk
            async for chunk in chat_utils._stream_agent_with_memory(
                db_uri="postgresql://test",
                async_dict_row_factory=mock.Mock(),
                chatfactory=chatfactory,
                body=mock.Mock(query="q", corpora=None, sdg_filter=None),
                sp=mock.Mock(),
                background_tasks=mock.Mock(),
                thread_id=uuid.uuid4(),
            )
        ]

        chatfactory.agent_get_latest_docs.assert_not_called()
        self.assertEqual(len(chunks), 2)

    @mock.patch("src.app.chat.services.chat_utils.AsyncPostgresSaver")
    @mock.patch("psycopg.AsyncConnection.connect", new_callable=mock.AsyncMock)
    async def test_falls_back_to_latest_docs_when_no_tool_call_this_turn(
        self, mock_connect, mock_saver
    ):
        async def fake_agent_stream():
            yield {"status": "stop", "content": "answer reusing prior docs"}

        chatfactory = mock.Mock()
        chatfactory.agent_message = mock.AsyncMock(return_value=fake_agent_stream())
        chatfactory.agent_get_latest_docs = mock.AsyncMock(
            return_value=[{"id": "reused-doc"}]
        )

        chunks = [
            chunk
            async for chunk in chat_utils._stream_agent_with_memory(
                db_uri="postgresql://test",
                async_dict_row_factory=mock.Mock(),
                chatfactory=chatfactory,
                body=mock.Mock(query="q", corpora=None, sdg_filter=None),
                sp=mock.Mock(),
                background_tasks=mock.Mock(),
                thread_id=uuid.uuid4(),
            )
        ]

        chatfactory.agent_get_latest_docs.assert_called_once()
        self.assertEqual(
            chunks[-1], {"status": "docs_final", "docs": [{"id": "reused-doc"}]}
        )


class TestStreamAgentResponse(unittest.IsolatedAsyncioTestCase):
    async def test_docs_final_chunk_overrides_docs_and_is_not_forwarded(self):
        async def fake_stream(**kwargs):
            yield {"status": "streaming", "content": "partial answer"}
            yield {"status": "docs_final", "docs": [{"id": "fallback-doc"}]}
            yield {"status": "stop", "content": "partial answer"}

        data_collection = mock.Mock()
        data_collection.register_chat_data = mock.AsyncMock(
            return_value=(None, uuid.uuid4())
        )

        with (
            mock.patch.object(
                chat_utils, "_stream_agent_with_memory", side_effect=fake_stream
            ),
            mock.patch.object(
                chat_utils, "_persist_validated_answer", new_callable=mock.AsyncMock
            ) as persist,
        ):
            self.persist = persist
            events = [
                event
                async for event in chat_utils._stream_agent_response(
                    db_uri="postgresql://test",
                    async_dict_row_factory=mock.Mock(),
                    body=mock.Mock(query="q"),
                    chatfactory=mock.Mock(),
                    sp=mock.Mock(),
                    background_tasks=mock.Mock(),
                    data_collection=data_collection,
                    session_id=None,
                    thread_id=uuid.uuid4(),
                )
            ]

        self.assertFalse(any('"status": "docs_final"' in e for e in events))
        self.assertTrue(any('"id": "fallback-doc"' in e for e in events))
        data_collection.register_chat_data.assert_called_once()
        _, kwargs = data_collection.register_chat_data.call_args
        self.assertEqual(kwargs["sources"], [{"id": "fallback-doc"}])

    async def _final_event(self, fake_stream):
        data_collection = mock.Mock()
        data_collection.register_chat_data = mock.AsyncMock(
            return_value=(None, uuid.uuid4())
        )

        with (
            mock.patch.object(
                chat_utils, "_stream_agent_with_memory", side_effect=fake_stream
            ),
            mock.patch.object(
                chat_utils, "_persist_validated_answer", new_callable=mock.AsyncMock
            ) as persist,
        ):
            self.persist = persist
            events = [
                event
                async for event in chat_utils._stream_agent_response(
                    db_uri="postgresql://test",
                    async_dict_row_factory=mock.Mock(),
                    body=mock.Mock(query="q"),
                    chatfactory=mock.Mock(),
                    sp=mock.Mock(),
                    background_tasks=mock.Mock(),
                    data_collection=data_collection,
                    session_id=None,
                    thread_id=uuid.uuid4(),
                )
            ]

        raw = events[-1]
        payload = json.loads(
            "".join(line[len("data: ") :] for line in raw.splitlines() if line)
        )
        return payload, data_collection

    async def test_final_event_carries_linkified_content_when_streamed(self):
        docs = [{"document_url": "https://example.org/doc1"}]

        async def fake_stream(**kwargs):
            yield {"status": "processing", "docs": docs}
            yield {"status": "streaming", "content": "Clean water "}
            yield {"status": "streaming", "content": "matters [Doc 1]."}
            yield {"status": "stop", "content": ""}

        payload, data_collection = await self._final_event(fake_stream)

        expected = "Clean water matters [[Doc 1]](https://example.org/doc1)."
        self.assertEqual(payload["status"], "stop")
        # content stays empty so a client appending chunks does not duplicate it
        self.assertEqual(payload["content"], "")
        self.assertEqual(payload["final_content"], expected)
        _, kwargs = data_collection.register_chat_data.call_args
        self.assertEqual(kwargs["answer_content"], expected)

    async def test_final_event_omits_final_content_when_nothing_to_linkify(self):
        async def fake_stream(**kwargs):
            yield {"status": "streaming", "content": "No citation here."}
            yield {"status": "stop", "content": ""}

        payload, _ = await self._final_event(fake_stream)

        self.assertEqual(payload["content"], "")
        self.assertNotIn("final_content", payload)

    async def test_final_event_sends_linkified_content_when_nothing_streamed(self):
        docs = [{"document_url": "https://example.org/doc1"}]

        async def fake_stream(**kwargs):
            yield {"status": "processing", "docs": docs}
            yield {"status": "stop", "content": "See [Doc 1]."}

        payload, _ = await self._final_event(fake_stream)

        self.assertEqual(payload["content"], "See [[Doc 1]](https://example.org/doc1).")
        self.assertNotIn("final_content", payload)

    async def test_final_event_removes_invented_link_and_stores_validated_text(self):
        docs = [{"document_url": "https://example.org/doc1"}]

        async def fake_stream(**kwargs):
            yield {"status": "processing", "docs": docs}
            yield {
                "status": "streaming",
                "content": "Valid [[Doc 1]](https://example.org/doc1). ",
            }
            yield {
                "status": "streaming",
                "content": "Invented [[Doc 1]](https://fake.example/x).",
            }
            yield {"status": "stop", "content": ""}

        payload, data_collection = await self._final_event(fake_stream)

        final = payload["final_content"]
        self.assertIn("[[Doc 1]](https://example.org/doc1)", final)
        self.assertNotIn("fake.example", final)
        self.assertIn("_Note", final)
        _, kwargs = data_collection.register_chat_data.call_args
        self.assertEqual(kwargs["answer_content"], final)
        # the turn's validated text is stored, with this turn's documents
        _, persisted = self.persist.await_args
        self.assertTrue(persisted["changed"])
        self.assertEqual(persisted["docs"], docs)

    async def test_final_event_strips_citations_on_turn_without_documents(self):
        async def fake_stream(**kwargs):
            yield {
                "status": "streaming",
                "content": "CCS works [[Doc 1]](https://iea.example/r).",
            }
            yield {"status": "stop", "content": ""}

        payload, _ = await self._final_event(fake_stream)

        self.assertNotIn("[Doc 1]", payload["final_content"])
        self.assertNotIn("iea.example", payload["final_content"])
        self.assertTrue(
            payload["final_content"].startswith("CCS works _(reference removed)_.")
        )

    async def test_final_event_unchanged_when_citations_valid(self):
        docs = [{"document_url": "https://example.org/doc1"}]

        async def fake_stream(**kwargs):
            yield {"status": "processing", "docs": docs}
            yield {
                "status": "streaming",
                "content": "Valid [[Doc 1]](https://example.org/doc1).",
            }
            yield {"status": "stop", "content": ""}

        payload, _ = await self._final_event(fake_stream)

        self.assertEqual(payload["content"], "")
        self.assertNotIn("final_content", payload)

    async def test_stream_error_emits_error_event_and_skips_registration(self):
        async def failing_stream(**kwargs):
            yield {"status": "streaming", "content": "partial"}
            raise Exception("qdrant down")

        data_collection = mock.Mock()
        data_collection.register_chat_data = mock.AsyncMock()

        with mock.patch.object(
            chat_utils, "_stream_agent_with_memory", side_effect=failing_stream
        ):
            events = [
                event
                async for event in chat_utils._stream_agent_response(
                    db_uri="postgresql://test",
                    async_dict_row_factory=mock.Mock(),
                    body=mock.Mock(query="q"),
                    chatfactory=mock.Mock(),
                    sp=mock.Mock(),
                    background_tasks=mock.Mock(),
                    data_collection=data_collection,
                    session_id=None,
                    thread_id=uuid.uuid4(),
                )
            ]

        self.assertEqual(len(events), 2)
        self.assertIn('"status": "error"', events[-1])
        self.assertIn('"code": "CHAT_STREAM_ERROR"', events[-1])
        data_collection.register_chat_data.assert_not_called()

    async def test_stream_database_error_is_logged_without_its_message(self):
        secret = "s3cr%Og-password"

        async def failing_stream(**kwargs):
            raise psycopg.ProgrammingError(f'invalid percent-encoded token: "{secret}"')
            yield  # pragma: no cover - makes this an async generator

        with (
            mock.patch.object(
                chat_utils, "_stream_agent_with_memory", side_effect=failing_stream
            ),
            mock.patch.object(chat_utils, "logger") as logger,
        ):
            events = [
                event
                async for event in chat_utils._stream_agent_response(
                    db_uri="dbname=test",
                    async_dict_row_factory=mock.Mock(),
                    body=mock.Mock(query="q"),
                    chatfactory=mock.Mock(),
                    sp=mock.Mock(),
                    background_tasks=mock.Mock(),
                    data_collection=mock.Mock(),
                    session_id=None,
                    thread_id=uuid.uuid4(),
                )
            ]

        self.assertIn('"code": "CHAT_STREAM_ERROR"', events[-1])
        logged = " ".join(str(arg) for arg in logger.error.call_args.args)
        self.assertIn("ProgrammingError", logged)
        self.assertNotIn(secret, logged)

    async def test_stream_keeps_non_database_error_messages(self):
        async def failing_stream(**kwargs):
            raise RuntimeError("qdrant down")
            yield  # pragma: no cover - makes this an async generator

        with (
            mock.patch.object(
                chat_utils, "_stream_agent_with_memory", side_effect=failing_stream
            ),
            mock.patch.object(chat_utils, "logger") as logger,
        ):
            async for _ in chat_utils._stream_agent_response(
                db_uri="dbname=test",
                async_dict_row_factory=mock.Mock(),
                body=mock.Mock(query="q"),
                chatfactory=mock.Mock(),
                sp=mock.Mock(),
                background_tasks=mock.Mock(),
                data_collection=mock.Mock(),
                session_id=None,
                thread_id=uuid.uuid4(),
            ):
                pass

        self.assertIn("qdrant down", logger.error.call_args.args)


class TestPersistValidatedAnswer(unittest.IsolatedAsyncioTestCase):
    async def _persist(self, chatfactory, changed=True, ids=("m1",), memory_ctx=None):
        @asynccontextmanager
        async def default_ctx(*args, **kwargs):
            yield "memory"

        with mock.patch.object(
            chat_utils, "_agent_memory", side_effect=memory_ctx or default_ctx
        ) as ctx:
            result = await chat_utils._persist_validated_answer(
                db_uri="postgresql://test",
                async_dict_row_factory=mock.Mock(),
                chatfactory=chatfactory,
                thread_id=uuid.uuid4(),
                message_ids=list(ids),
                docs=[{"document_url": "https://example.org/1"}],
                query="why?",
                changed=changed,
            )
        return result, ctx

    async def test_unchanged_answer_opens_no_connection(self):
        chatfactory = mock.Mock()
        chatfactory.agent_store_validated_answer = mock.AsyncMock()

        for changed, ids in ((False, ("m1",)), (True, ())):
            result, ctx = await self._persist(chatfactory, changed, ids)
            self.assertFalse(result)
            ctx.assert_not_called()
        chatfactory.agent_store_validated_answer.assert_not_called()

    async def test_changed_answer_is_written_with_turn_ids_and_validator(self):
        chatfactory = mock.Mock()
        chatfactory.agent_store_validated_answer = mock.AsyncMock(return_value=True)

        result, _ = await self._persist(chatfactory, ids=("pre", "answer"))

        self.assertTrue(result)
        _, memory, ids, validate = (
            chatfactory.agent_store_validated_answer.await_args.args
        )
        self.assertEqual((memory, ids), ("memory", ["pre", "answer"]))
        # the validator uses this turn's documents
        self.assertEqual(
            validate("See [Doc 1]."), "See [[Doc 1]](https://example.org/1)."
        )
        self.assertNotIn("fake", validate("See [[Doc 1]](https://fake.example)."))

    async def test_failure_is_logged_without_its_message(self):
        @asynccontextmanager
        async def failing_ctx(*args, **kwargs):
            raise psycopg.OperationalError("password=secret host unreachable")
            yield

        chatfactory = mock.Mock()
        with self.assertLogs(chat_utils.logger.name, level="ERROR") as logs:
            result, _ = await self._persist(chatfactory, memory_ctx=failing_ctx)

        self.assertFalse(result)
        self.assertNotIn("secret", " ".join(logs.output))

    async def test_write_completes_when_the_client_disconnects_during_it(self):
        started, release = asyncio.Event(), asyncio.Event()
        done = []

        async def slow_store(*args):
            started.set()
            await release.wait()
            done.append(True)
            return True

        chatfactory = mock.Mock()
        chatfactory.agent_store_validated_answer = slow_store

        task = asyncio.ensure_future(self._persist(chatfactory))
        await started.wait()
        task.cancel()  # what a client disconnect does to the response generator
        with self.assertRaises(asyncio.CancelledError):
            await task
        release.set()
        for _ in range(5):
            await asyncio.sleep(0)
        self.assertEqual(done, [True])


if __name__ == "__main__":
    unittest.main()
