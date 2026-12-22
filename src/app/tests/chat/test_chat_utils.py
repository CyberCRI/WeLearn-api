import json
import unittest
import uuid
from datetime import datetime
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
    async def test_skips_state_fetch_when_tool_call_happened_this_turn(self):
        async def fake_agent_stream():
            yield {"status": "processing", "docs": [{"id": "fresh-doc"}]}
            yield {"status": "streaming", "content": "answer"}

        chatfactory = mock.Mock()
        chatfactory.agent_message = mock.AsyncMock(return_value=fake_agent_stream())
        chatfactory.agent_get_latest_docs = mock.AsyncMock()

        chunks = [
            chunk
            async for chunk in chat_utils._stream_agent_with_memory(
                memory=mock.Mock(),
                chatfactory=chatfactory,
                body=mock.Mock(query="q", corpora=None, sdg_filter=None),
                sp=mock.Mock(),
                background_tasks=mock.Mock(),
                thread_id=uuid.uuid4(),
            )
        ]

        chatfactory.agent_get_latest_docs.assert_not_called()
        self.assertEqual(len(chunks), 2)

    async def test_falls_back_to_latest_docs_when_no_tool_call_this_turn(self):
        async def fake_agent_stream():
            yield {"status": "streaming", "content": "answer reusing prior docs"}

        chatfactory = mock.Mock()
        chatfactory.agent_message = mock.AsyncMock(return_value=fake_agent_stream())
        chatfactory.agent_get_latest_docs = mock.AsyncMock(
            return_value=[{"id": "reused-doc"}]
        )

        chunks = [
            chunk
            async for chunk in chat_utils._stream_agent_with_memory(
                memory=mock.Mock(),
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

        data_collection = mock.Mock()
        data_collection.register_chat_data = mock.AsyncMock(
            return_value=(None, uuid.uuid4())
        )

        with mock.patch.object(
            chat_utils, "_stream_agent_with_memory", side_effect=fake_stream
        ):
            events = [
                event
                async for event in chat_utils._stream_agent_response(
                    memory=mock.Mock(),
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

    async def test_registers_question_time_and_filters(self):
        streamed_at = []

        async def fake_stream(**kwargs):
            streamed_at.append(datetime.now())
            yield {"status": "streaming", "content": "answer"}

        data_collection = mock.Mock()
        data_collection.register_chat_data = mock.AsyncMock(
            return_value=(None, uuid.uuid4())
        )

        with mock.patch.object(
            chat_utils, "_stream_agent_with_memory", side_effect=fake_stream
        ):
            [
                event
                async for event in chat_utils._stream_agent_response(
                    memory=mock.Mock(),
                    body=mock.Mock(query="q", sdg_filter=[6], corpora=["conversation"]),
                    chatfactory=mock.Mock(),
                    sp=mock.Mock(),
                    background_tasks=mock.Mock(),
                    data_collection=data_collection,
                    session_id=None,
                    thread_id=uuid.uuid4(),
                )
            ]

        _, kwargs = data_collection.register_chat_data.call_args
        self.assertLessEqual(kwargs["asked_at"], streamed_at[0])
        self.assertEqual(kwargs["sdg_filter"], [6])
        self.assertEqual(kwargs["corpora"], ["conversation"])

    async def _final_event(self, fake_stream):
        data_collection = mock.Mock()
        data_collection.register_chat_data = mock.AsyncMock(
            return_value=(None, uuid.uuid4())
        )

        with mock.patch.object(
            chat_utils, "_stream_agent_with_memory", side_effect=fake_stream
        ):
            events = [
                event
                async for event in chat_utils._stream_agent_response(
                    memory=mock.Mock(),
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

        payload, data_collection = await self._final_event(fake_stream)

        expected = "Clean water matters [[Doc 1]](https://example.org/doc1)."
        self.assertEqual(payload["status"], "stop")
        # content stays empty so a client appending chunks does not duplicate it
        self.assertEqual(payload["content"], "")
        self.assertEqual(payload["final_content"], expected)
        _, kwargs = data_collection.register_chat_data.call_args
        self.assertEqual(kwargs["answer_content"], expected)

    async def test_final_event_counts_the_citations_removed(self):
        docs = [{"document_url": "https://example.org/doc1"}]

        async def fake_stream(**kwargs):
            yield {"status": "processing", "docs": docs}
            yield {"status": "streaming", "content": "Valid [Doc 1]. "}
            yield {
                "status": "streaming",
                "content": "Invented [[Doc 1]](https://fake.example/x).",
            }

        payload, data_collection = await self._final_event(fake_stream)

        expected = "Valid [[Doc 1]](https://example.org/doc1). Invented."
        self.assertEqual(payload["final_content"], expected)
        self.assertEqual(payload["citations_removed"], 1)
        _, kwargs = data_collection.register_chat_data.call_args
        self.assertEqual(kwargs["answer_content"], expected)

    async def test_registers_the_docs_the_checked_answer_cites(self):
        docs = [
            {"document_url": "https://example.org/doc1"},
            {"document_url": "https://example.org/doc2"},
        ]

        async def fake_stream(**kwargs):
            yield {"status": "processing", "docs": docs}
            yield {"status": "streaming", "content": "Water [Doc 2]. "}
            yield {
                "status": "streaming",
                "content": "Invented [[Doc 1]](https://fake.example/x).",
            }

        _, data_collection = await self._final_event(fake_stream)

        _, kwargs = data_collection.register_chat_data.call_args
        self.assertEqual(kwargs["cited_doc_numbers"], {2})

    async def test_final_event_omits_final_content_when_nothing_to_linkify(self):
        async def fake_stream(**kwargs):
            yield {"status": "streaming", "content": "No citation here."}

        payload, _ = await self._final_event(fake_stream)

        self.assertEqual(payload["content"], "")
        self.assertNotIn("final_content", payload)
        self.assertEqual(payload["citations_removed"], 0)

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
                    memory=mock.Mock(),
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
                    memory=mock.Mock(),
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
                memory=mock.Mock(),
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


if __name__ == "__main__":
    unittest.main()
