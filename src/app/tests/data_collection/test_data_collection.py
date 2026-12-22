import unittest
import uuid
from datetime import datetime
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from starlette.requests import Request

from src.app.data_collection.services.data_collection import (
    DataCollection,
    _cache,
    get_data_collection_service,
)


async def fake_run_in_threadpool(func, *args, **kwargs):
    return func(*args, **kwargs)


class TestDataCollectionCampaignState(unittest.TestCase):
    def setUp(self):
        _cache["is_campaign_active"] = None
        _cache["expires"] = None

    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    def test_campaign_active(self, mock_get_campaign):
        mock_campaign = MagicMock()
        mock_campaign.is_active = True
        mock_get_campaign.return_value = mock_campaign

        dc = DataCollection(origin="workshop.example.com")

        self.assertTrue(dc.collects_by_origin)

    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    def test_campaign_inactive(self, mock_get_campaign):
        mock_campaign = MagicMock()
        mock_campaign.is_active = False
        mock_get_campaign.return_value = mock_campaign

        dc = DataCollection(origin="workshop.example.com")

        self.assertFalse(dc.collects_by_origin)

    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    def test_non_workshop_origin(self, mock_get_campaign):
        mock_campaign = MagicMock()
        mock_campaign.is_active = True
        mock_get_campaign.return_value = mock_campaign

        dc = DataCollection(origin="example.com")

        self.assertFalse(dc.collects_by_origin)


class TestGetDataCollectionService(unittest.TestCase):
    @patch("src.app.data_collection.services.data_collection.DataCollection")
    def test_origin_is_optional(self, mock_data_collection):
        request = Request(
            {
                "type": "http",
                "headers": [],
            }
        )

        get_data_collection_service(request)

        mock_data_collection.assert_called_once_with(origin="")

    @patch("src.app.data_collection.services.data_collection.DataCollection")
    def test_origin_is_normalized(self, mock_data_collection):
        request = Request(
            {
                "type": "http",
                "headers": [(b"origin", b"https://www.example.com")],
            }
        )

        get_data_collection_service(request)

        mock_data_collection.assert_called_once_with(origin="example.com")


class TestRegisterChatData(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _cache["is_campaign_active"] = True
        _cache["expires"] = None

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch("src.app.data_collection.services.data_collection.write_chat_answer")
    @patch("src.app.data_collection.services.data_collection.write_user_query")
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_chat_data_success(
        self, mock_campaign, mock_get_user, mock_write_query, mock_write_answer, _
    ):
        mock_campaign.return_value = MagicMock(is_active=True)

        user_id = uuid.uuid4()
        conversation_id = uuid.uuid4()
        message_id = uuid.uuid4()

        mock_get_user.return_value = user_id
        mock_write_query.return_value = (conversation_id, message_id)
        mock_write_answer.return_value = message_id

        dc = DataCollection(origin="workshop.example.com")

        result = await dc.register_chat_data(
            session_id=str(uuid.uuid4()),
            user_query="hello",
            conversation_id=None,
            answer_content="hi",
            sources=[],
        )

        self.assertEqual(result, (conversation_id, message_id))
        mock_write_answer.assert_called_once_with(
            user_id, "hi", [], conversation_id, "chat", None
        )

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch("src.app.data_collection.services.data_collection.write_chat_answer")
    @patch("src.app.data_collection.services.data_collection.write_user_query")
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_chat_data_passes_the_cited_docs_on(
        self, mock_campaign, mock_get_user, mock_write_query, mock_write_answer, _
    ):
        mock_campaign.return_value = MagicMock(is_active=True)
        user_id, conversation_id = uuid.uuid4(), uuid.uuid4()
        mock_get_user.return_value = user_id
        mock_write_query.return_value = (conversation_id, uuid.uuid4())
        mock_write_answer.return_value = uuid.uuid4()

        dc = DataCollection(origin="workshop.example.com")
        await dc.register_chat_data(
            session_id=str(uuid.uuid4()),
            user_query="hello",
            conversation_id=conversation_id,
            answer_content="hi [[Doc 2]](https://example.org)",
            sources=[],
            cited_doc_numbers={2},
        )

        mock_write_answer.assert_called_once_with(
            user_id,
            "hi [[Doc 2]](https://example.org)",
            [],
            conversation_id,
            "chat",
            {2},
        )

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch("src.app.data_collection.services.data_collection.write_filters_search")
    @patch("src.app.data_collection.services.data_collection.write_chat_answer")
    @patch("src.app.data_collection.services.data_collection.write_user_query")
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_chat_data_keeps_question_time_and_filters(
        self,
        mock_campaign,
        mock_get_user,
        mock_write_query,
        mock_write_answer,
        mock_write_filters,
        _,
    ):
        mock_campaign.return_value = MagicMock(is_active=True)
        user_id = uuid.uuid4()
        conversation_id = uuid.uuid4()
        question_id = uuid.uuid4()
        mock_get_user.return_value = user_id
        mock_write_query.return_value = (conversation_id, question_id)
        mock_write_answer.return_value = uuid.uuid4()
        asked_at = datetime(2027, 1, 15, 9, 30, 0)

        dc = DataCollection(origin="workshop.example.com")
        await dc.register_chat_data(
            session_id=str(uuid.uuid4()),
            user_query="hello",
            conversation_id=conversation_id,
            answer_content="hi",
            sources=[],
            asked_at=asked_at,
            sdg_filter=[6],
            corpora=["conversation"],
        )

        # the question keeps the time the request arrived, not the answer's
        mock_write_query.assert_called_once_with(
            user_id, "hello", conversation_id, "chat", asked_at
        )
        # the filters go on the question, as for a search
        mock_write_filters.assert_called_once_with(question_id, [6], ["conversation"])

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch("src.app.data_collection.services.data_collection.write_filters_search")
    @patch("src.app.data_collection.services.data_collection.write_chat_answer")
    @patch("src.app.data_collection.services.data_collection.write_user_query")
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_chat_data_without_filters_writes_none(
        self,
        mock_campaign,
        mock_get_user,
        mock_write_query,
        mock_write_answer,
        mock_write_filters,
        _,
    ):
        mock_campaign.return_value = MagicMock(is_active=True)
        mock_get_user.return_value = uuid.uuid4()
        mock_write_query.return_value = (uuid.uuid4(), uuid.uuid4())
        mock_write_answer.return_value = uuid.uuid4()

        dc = DataCollection(origin="workshop.example.com")
        await dc.register_chat_data(
            session_id=str(uuid.uuid4()),
            user_query="hello",
            conversation_id=None,
            answer_content="hi",
            sources=[],
        )

        mock_write_filters.assert_not_called()

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch("src.app.data_collection.services.data_collection.write_chat_answer")
    @patch("src.app.data_collection.services.data_collection.write_user_query")
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_chat_data_no_session(self, *args):
        dc = DataCollection(origin="workshop.example.com")

        with self.assertRaises(HTTPException) as ctx:
            await dc.register_chat_data(
                session_id=None,
                user_query="hello",
                conversation_id=None,
                answer_content="hi",
                sources=[],
            )

        self.assertEqual(ctx.exception.status_code, 401)

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch(
        "src.app.data_collection.services.data_collection.get_user_from_session_id",
        return_value=None,
    )
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_chat_data_user_not_found(self, mock_campaign, _, __):
        mock_campaign.return_value = MagicMock(is_active=True)

        dc = DataCollection(origin="workshop.example.com")

        with self.assertRaises(HTTPException) as ctx:
            await dc.register_chat_data(
                session_id=str(uuid.uuid4()),
                user_query="hello",
                conversation_id=None,
                answer_content="hi",
                sources=[],
            )

        self.assertEqual(ctx.exception.status_code, 401)


class TestRegisterDocumentClick(unittest.IsolatedAsyncioTestCase):
    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch(
        "src.app.data_collection.services.data_collection.update_returned_document_click"
    )
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_document_click(self, mock_campaign, mock_update, _):
        mock_campaign.return_value = MagicMock(is_active=True)

        dc = DataCollection(origin="workshop.example.com")

        doc_id = uuid.uuid4()
        message_id = uuid.uuid4()

        await dc.register_document_click(doc_id, message_id)

        mock_update.assert_called_once_with(doc_id, message_id, None)

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch(
        "src.app.data_collection.services.data_collection.update_returned_document_click"
    )
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_document_click_by_thread(
        self, mock_campaign, mock_update, _
    ):
        mock_campaign.return_value = MagicMock(is_active=True)
        mock_update.return_value = False
        dc = DataCollection(origin="workshop.example.com")
        doc_id, thread_id = uuid.uuid4(), uuid.uuid4()

        with self.assertLogs(
            "src.app.data_collection.services.data_collection", "INFO"
        ) as logs:
            await dc.register_document_click(doc_id, None, thread_id=thread_id)

        mock_update.assert_called_once_with(doc_id, None, thread_id)
        self.assertIn("no returned document matches", "\n".join(logs.output))


class TestRegisterDownloadSyllabus(unittest.IsolatedAsyncioTestCase):
    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch(
        "src.app.data_collection.services.data_collection.update_syllabus_retrieved_status"
    )
    @patch(
        "src.app.data_collection.services.data_collection.get_last_syllabus_id_for_user"
    )
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_syllabus_download(
        self,
        mock_campaign,
        mock_get_user,
        mock_get_last_syllabus_id,
        mock_update_syllabus,
        _,
    ):
        mock_campaign.return_value = MagicMock(is_active=True)

        user_id = uuid.uuid4()
        syllabus_id = uuid.uuid4()

        mock_get_user.return_value = user_id
        mock_get_last_syllabus_id.return_value = syllabus_id

        dc = DataCollection(origin="workshop.example.com")

        await dc.register_syllabus_download(session_id=uuid.uuid4())

        mock_update_syllabus.assert_called_once_with(syllabus_id)


class TestRegisterSyllabus(unittest.IsolatedAsyncioTestCase):
    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch("src.app.data_collection.services.data_collection.write_user_query")
    @patch(
        "src.app.data_collection.services.data_collection.get_last_syllabus_conversation_id"
    )
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_syllabus_update(
        self,
        mock_campaign,
        mock_get_user,
        mock_get_last_syllabus_conversation_id,
        mock_write_user_query,
        _,
    ):
        mock_campaign.return_value = MagicMock(is_active=True)

        user_id = uuid.uuid4()
        conversation_id = uuid.uuid4()

        mock_get_user.return_value = user_id
        mock_get_last_syllabus_conversation_id.return_value = conversation_id
        dc = DataCollection(origin="workshop.example.com")

        await dc.register_syllabus_update(
            session_id=uuid.uuid4(),
            syllabus_content="syllabus query",
        )

        mock_write_user_query.assert_called_once_with(
            user_id, "syllabus query", conversation_id, "syllabus_user_update"
        )

    @patch(
        "src.app.data_collection.services.data_collection.run_in_threadpool",
        side_effect=fake_run_in_threadpool,
    )
    @patch("src.app.data_collection.services.data_collection.write_returned_docs")
    @patch("src.app.data_collection.services.data_collection.write_chat_answer")
    @patch("src.app.data_collection.services.data_collection.write_user_query")
    @patch("src.app.data_collection.services.data_collection.get_user_from_session_id")
    @patch(
        "src.app.data_collection.services.data_collection.get_current_data_collection_campaign"
    )
    async def test_register_syllabus_data(
        self,
        mock_campaign,
        mock_get_user,
        mock_write_user_query,
        mock_write_chat_answer,
        mock_write_returned_docs,
        _,
    ):
        mock_campaign.return_value = MagicMock(is_active=True)
        user_id = uuid.uuid4()
        conversation_id = uuid.uuid4()
        message_id = uuid.uuid4()

        mock_get_user.return_value = user_id
        mock_write_user_query.return_value = (conversation_id, message_id)
        mock_write_chat_answer.return_value = message_id
        dc = DataCollection(origin="workshop.example.com")

        await dc.register_syllabus_data(
            session_id=uuid.uuid4(),
            user_data='{"course_title": "course title"}',
            documents=[],
            agent_answer="SyllabusResponse content",
            feature="syllabus_creation",
        )

        mock_write_chat_answer.assert_called_once_with(
            user_id,
            "SyllabusResponse content",
            None,
            conversation_id,
            "syllabus_creation",
        )

        mock_write_returned_docs.assert_not_called()
