import unittest
import uuid
from unittest import mock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.app.core.config import settings
from src.main import app

client = TestClient(app)


source_example = [
    {
        "score": 0.636549,
        "payload": {
            "document_corpus": "testCorpus",
            "document_sub_corpus": "testsubCorpus",
            "document_desc": "testDesc",
            "document_details": {
                "author": "testAuthor",
                "duration": 276,
                "readability": 42.61,
                "source": "au",
            },
            "document_id": "12345678-1234-5678-1234-567812345678",
            "document_lang": "en",
            "document_scrape_date": "testDate",
            "document_sdg": [11, 12, 13, 15, 2, 8],
            "document_title": "testTitle",
            "document_url": "testUrl",
            "slice_content": "testContent",
            "slice_sdg": 15,
        },
    }
]


def _extract_document_id(doc):
    if "payload" in doc and isinstance(doc["payload"], dict):
        document_id = doc["payload"].get("document_id")
        if document_id is not None:
            return str(document_id)
    if "id" in doc:
        return str(doc["id"])
    return ""


# thread ownership is covered in test_chat_api_extra.py and test_thread_access.py
@mock.patch("src.app.chat.api.router.ensure_thread_access", new=mock.AsyncMock())
@mock.patch("src.app.chat.api.router.check_thread_access", new=mock.AsyncMock())
@mock.patch("src.app.data_collection.infra.queries.session_maker")
@mock.patch(
    "src.app.shared.infra.security.check_api_key_sync",
    new=mock.MagicMock(return_value=True),
)
class QnATests(unittest.IsolatedAsyncioTestCase):
    @mock.patch("psycopg.AsyncConnection.connect", new_callable=mock.AsyncMock)
    @mock.patch(
        "src.app.shared.infra.security.check_api_key_sync",
        new=mock.MagicMock(return_value=True),
    )
    @mock.patch("src.app.chat.services.abst_chat.AbstractChat.agent_message")
    def test_chat_agent(self, agent_message_mock, *mocks):
        agent_message_mock.return_value = {
            "messages": [
                mock.Mock(content="Agent response 1"),
                mock.Mock(content="Agent response 2"),
            ]
        }

        with TestClient(app) as client:
            response = client.post(
                f"{settings.API_V1_STR}/qna/chat/agent",
                json={
                    "query": "What are the SDGs?",
                    "thread_id": str(uuid.uuid4()),
                    "corpora": ["corpus1"],
                    "sdg_filter": [1, 2, 3],
                },
                headers={"X-API-Key": "test", "origin": "test"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("content", response.json())
            self.assertIn("docs", response.json())

    @mock.patch("psycopg.AsyncConnection.connect", new_callable=mock.AsyncMock)
    @mock.patch(
        "src.app.shared.infra.security.check_api_key_sync",
        new=mock.MagicMock(return_value=True),
    )
    @mock.patch(
        "src.app.chat.services.abst_chat.AbstractChat.agent_store_validated_answer",
        new_callable=mock.AsyncMock,
    )
    @mock.patch("src.app.chat.services.abst_chat.AbstractChat.agent_message")
    def test_chat_agent_validates_citation_provenance(
        self, agent_message_mock, replace_mock, *mocks
    ):
        docs = [
            {
                **source_example[0],
                "payload": {
                    **source_example[0]["payload"],
                    "document_url": "https://example.org/1",
                },
            }
        ]
        agent_message_mock.return_value = {
            "messages": [
                HumanMessage(content="q"),
                AIMessage(content=""),
                ToolMessage(content="...", tool_call_id="1", artifact=docs),
                AIMessage(
                    content="Valid [Doc 1]. Invented [[Doc 1]](https://fake.example/r). "
                    "Out of range [[Doc 9]](https://other.example).",
                    id="answer-1",
                ),
            ]
        }

        with TestClient(app) as client:
            response = client.post(
                f"{settings.API_V1_STR}/qna/chat/agent",
                json={"query": "What are the SDGs?", "thread_id": str(uuid.uuid4())},
                headers={"X-API-Key": "test", "origin": "test"},
            )
            self.assertEqual(response.status_code, 200)
            content = response.json()["content"]
            self.assertIn("[[Doc 1]](https://example.org/1)", content)
            self.assertNotIn("fake.example", content)
            self.assertNotIn("[Doc 9]", content)
            # the validated answer replaces the raw one in the thread history
            replace_mock.assert_awaited_once()
            _, _, turn_ids, validate = replace_mock.await_args.args
            self.assertEqual(turn_ids, ["answer-1"])
            raw_answer = agent_message_mock.return_value["messages"][-1].content
            self.assertEqual(validate(raw_answer), content)

    @mock.patch("psycopg.AsyncConnection.connect", new_callable=mock.AsyncMock)
    @mock.patch(
        "src.app.shared.infra.security.check_api_key_sync",
        new=mock.MagicMock(return_value=True),
    )
    @mock.patch("src.app.chat.services.abst_chat.AbstractChat.agent_message")
    def test_chat_agent_returns_only_latest_tool_call_docs(
        self, agent_message_mock, *mocks
    ):
        earlier_doc_id = "11111111-1111-4111-8111-111111111111"
        latest_doc_id = "22222222-2222-4222-8222-222222222222"
        earlier_docs = [
            {
                **source_example[0],
                "payload": {
                    **source_example[0]["payload"],
                    "document_id": earlier_doc_id,
                },
            }
        ]
        latest_docs = [
            {
                **source_example[0],
                "payload": {
                    **source_example[0]["payload"],
                    "document_id": latest_doc_id,
                },
            }
        ]
        agent_message_mock.return_value = {
            "messages": [
                HumanMessage(content="first question"),
                AIMessage(content=""),
                ToolMessage(content="...", tool_call_id="1", artifact=earlier_docs),
                AIMessage(content="answer using earlier docs"),
                HumanMessage(content="second, unrelated question"),
                AIMessage(content=""),
                ToolMessage(content="...", tool_call_id="2", artifact=latest_docs),
                AIMessage(content="answer using latest docs"),
            ]
        }

        with TestClient(app) as client:
            response = client.post(
                f"{settings.API_V1_STR}/qna/chat/agent",
                json={
                    "query": "a second, unrelated question",
                    "thread_id": str(uuid.uuid4()),
                    "corpora": ["corpus1"],
                    "sdg_filter": [1, 2, 3],
                },
                headers={"X-API-Key": "test", "origin": "test"},
            )
            self.assertEqual(response.status_code, 200)
            returned_ids = [
                _extract_document_id(doc) for doc in response.json()["docs"]
            ]
            self.assertEqual(returned_ids, [latest_doc_id])

    @mock.patch("psycopg.AsyncConnection.connect", new_callable=mock.AsyncMock)
    @mock.patch(
        "src.app.shared.infra.security.check_api_key_sync",
        new=mock.MagicMock(return_value=True),
    )
    @mock.patch("src.app.chat.services.abst_chat.AbstractChat.agent_message")
    def test_chat_agent_reuses_docs_when_no_new_search(
        self, agent_message_mock, *mocks
    ):
        reused_doc_id = "33333333-3333-4333-8333-333333333333"
        docs = [
            {
                **source_example[0],
                "payload": {
                    **source_example[0]["payload"],
                    "document_id": reused_doc_id,
                },
            }
        ]
        agent_message_mock.return_value = {
            "messages": [
                HumanMessage(content="first question"),
                AIMessage(content=""),
                ToolMessage(content="...", tool_call_id="1", artifact=docs),
                AIMessage(content="answer"),
                HumanMessage(content="follow-up needing no new search"),
                AIMessage(content="answer reusing the same docs"),
            ]
        }

        with TestClient(app) as client:
            response = client.post(
                f"{settings.API_V1_STR}/qna/chat/agent",
                json={
                    "query": "follow-up needing no new search",
                    "thread_id": str(uuid.uuid4()),
                    "corpora": ["corpus1"],
                    "sdg_filter": [1, 2, 3],
                },
                headers={"X-API-Key": "test", "origin": "test"},
            )
            self.assertEqual(response.status_code, 200)
            returned_ids = [
                _extract_document_id(doc) for doc in response.json()["docs"]
            ]
            self.assertEqual(returned_ids, [reused_doc_id])

    @mock.patch(
        "src.app.shared.infra.security.check_api_key_sync",
        new=mock.MagicMock(return_value=True),
    )
    @mock.patch(
        "src.app.chat.services.chat_utils.AsyncPostgresSaver",
        return_value=InMemorySaver(),
    )
    @mock.patch("src.app.chat.services.chat_utils.psycopg.AsyncConnection.connect")
    @mock.patch("src.app.chat.services.abst_chat.AbstractChat.agent_message")
    def test_chat_agent_stream(self, agent_message_mock, connect_mock, *mocks):
        fake_conn = mock.AsyncMock()
        # async with await AsyncConnection.connect(...) as conn:
        connect_mock.return_value.__aenter__.return_value = fake_conn

        async def _fake_stream():
            yield {"status": "test", "content": "fake content"}

        agent_message_mock.return_value = _fake_stream()

        with TestClient(app) as client:
            response = client.post(
                f"{settings.API_V1_STR}/qna/chat/agent_stream",
                json={
                    "query": "What are the SDGs?",
                    "thread_id": str(uuid.uuid4()),
                    "corpora": [],
                    "sdg_filter": [],
                },
                headers={"X-API-Key": "test", "origin": "test"},
            )

            self.assertEqual(response.status_code, 200)
            self.assertIn(
                'data: {"content": "fake content", "status": "test", "step": null, "label": null, "docs": null}',
                response.text,
            )
            self.assertTrue(agent_message_mock.called)
            self.assertTrue(agent_message_mock.call_args.kwargs["streamed_ans"])
