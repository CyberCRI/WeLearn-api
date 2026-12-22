import unittest
import uuid
from datetime import datetime, timedelta
from unittest.mock import patch

from qdrant_client.http.models import ScoredPoint
from welearn_database.data.models import (
    AnalyticForm,
    ChatMessage,
    DataCollectionCampaignManagement,
    FilterUsedInQuery,
    InferredUser,
    QuestionType,
    ReturnedDocument,
    Session,
)

from src.app.data_collection.infra import queries
from src.app.shared.domain.documents import (
    EnhancedDocumentSlice,
    EnhancedDocumentSlicePayloadModel,
)
from src.app.tests.data_collection.sqlite_db import make_sqlite_session_maker


def _payload(document_id: uuid.UUID) -> dict:
    return {
        "document_corpus": "corpus",
        "document_desc": "desc",
        "document_details": {},
        "document_id": str(document_id),
        "document_lang": "en",
        "document_sdg": [1],
        "document_title": "title",
        "document_url": "https://example.org",
        "slice_content": "content",
        "slice_sdg": 1,
    }


def _enhanced_slice(document_id: uuid.UUID) -> EnhancedDocumentSlice:
    return EnhancedDocumentSlice(
        score=0.9,
        payload=EnhancedDocumentSlicePayloadModel(**_payload(document_id)),
    )


class DataCollectionQueriesTestBase(unittest.TestCase):
    def setUp(self):
        self.engine, self.s_maker = make_sqlite_session_maker()
        patcher = patch(
            "src.app.data_collection.infra.queries.session_maker", self.s_maker
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.engine.dispose)

        self.user_id = uuid.uuid4()
        with self.s_maker() as s:
            s.add(InferredUser(id=self.user_id))
            s.commit()

    def _add_message(self, feature: str | None, created_at: datetime, **kwargs):
        msg = ChatMessage(
            id=kwargs.pop("id", uuid.uuid4()),
            inferred_user_id=kwargs.pop("user_id", self.user_id),
            role="user",
            textual_content="content",
            conversation_id=kwargs.pop("conversation_id", uuid.uuid4()),
            original_feature_name=feature,
            created_at=created_at,
            **kwargs,
        )
        with self.s_maker() as s:
            s.add(msg)
            s.commit()
            return msg.id, msg.conversation_id

    def _all(self, model):
        with self.s_maker() as s:
            return s.query(model).all()


class TestRegisterFormAnswers(DataCollectionQueriesTestBase):
    def test_register_form_answers_writes_row(self):
        session_id = uuid.uuid4()
        with self.s_maker() as s:
            s.add(
                Session(
                    id=session_id,
                    inferred_user_id=self.user_id,
                    end_at=datetime.now() + timedelta(hours=1),
                )
            )
            s.commit()

        queries.register_form_answers_sync(
            form_name="satisfaction",
            question="Did you like it?",
            answer="yes",
            answer_type=QuestionType.TEXT,
            session_id=session_id,
        )

        rows = self._all(AnalyticForm)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].form_name, "satisfaction")
        self.assertEqual(rows[0].question, "Did you like it?")
        self.assertEqual(rows[0].answer, "yes")
        self.assertEqual(rows[0].answer_type, QuestionType.TEXT)
        self.assertEqual(rows[0].session_id, session_id)


class TestWriteUserQuery(DataCollectionQueriesTestBase):
    def test_generates_conversation_id_when_missing(self):
        conversation_id, msg_id = queries.write_user_query(
            self.user_id, "what is sdg 1?", None, "search"
        )

        self.assertIsInstance(conversation_id, uuid.UUID)
        rows = self._all(ChatMessage)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].id, msg_id)
        self.assertEqual(rows[0].conversation_id, conversation_id)
        self.assertEqual(rows[0].role, "user")
        self.assertEqual(rows[0].textual_content, "what is sdg 1?")
        self.assertEqual(rows[0].original_feature_name, "search")
        self.assertEqual(rows[0].inferred_user_id, self.user_id)

    def test_keeps_given_conversation_id(self):
        given = uuid.uuid4()

        conversation_id, _ = queries.write_user_query(self.user_id, "q", given)

        self.assertEqual(conversation_id, given)
        rows = self._all(ChatMessage)
        self.assertEqual(rows[0].conversation_id, given)
        self.assertIsNone(rows[0].original_feature_name)

    def test_uses_the_given_created_at(self):
        asked_at = datetime(2027, 1, 15, 9, 30, 0)

        queries.write_user_query(self.user_id, "q", None, "chat", asked_at)

        rows = self._all(ChatMessage)
        self.assertEqual(rows[0].created_at, asked_at)


class TestWriteChatAnswer(DataCollectionQueriesTestBase):
    def test_writes_answer_without_docs(self):
        conversation_id = uuid.uuid4()

        msg_id = queries.write_chat_answer(
            self.user_id, "the answer", None, conversation_id, "chat"
        )

        rows = self._all(ChatMessage)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].id, msg_id)
        self.assertEqual(rows[0].role, "assistant")
        self.assertEqual(rows[0].textual_content, "the answer")
        self.assertEqual(rows[0].conversation_id, conversation_id)
        self.assertEqual(rows[0].original_feature_name, "chat")
        self.assertEqual(self._all(ReturnedDocument), [])

    def test_writes_answer_with_docs(self):
        doc_a, doc_b = uuid.uuid4(), uuid.uuid4()

        msg_id = queries.write_chat_answer(
            self.user_id,
            "the answer",
            [_enhanced_slice(doc_a), _enhanced_slice(doc_b)],
            uuid.uuid4(),
        )

        returned = self._all(ReturnedDocument)
        self.assertEqual({r.document_id for r in returned}, {doc_a, doc_b})
        self.assertTrue(all(r.message_id == msg_id for r in returned))
        self.assertTrue(all(r.is_clicked is False for r in returned))
        self.assertTrue(all(r.is_cited is None for r in returned))

    def test_writes_which_docs_the_answer_cites(self):
        doc_a, doc_b, doc_c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

        queries.write_chat_answer(
            self.user_id,
            "the answer [[Doc 2]](https://example.org)",
            [_enhanced_slice(doc) for doc in (doc_a, doc_b, doc_c)],
            uuid.uuid4(),
            "chat",
            cited={2},
        )

        cited = {r.document_id: r.is_cited for r in self._all(ReturnedDocument)}
        self.assertEqual(cited, {doc_a: False, doc_b: True, doc_c: False})


class TestWriteReturnedDocs(DataCollectionQueriesTestBase):
    def test_converts_scored_points_and_sets_clicked(self):
        msg_id, _ = self._add_message("search", datetime.now())
        doc_a, doc_b = uuid.uuid4(), uuid.uuid4()
        scored = ScoredPoint(id=1, version=0, score=0.5, payload=_payload(doc_a))

        queries.write_returned_docs(
            msg_id, [scored, _enhanced_slice(doc_b)], is_clicked=True
        )

        returned = self._all(ReturnedDocument)
        self.assertEqual({r.document_id for r in returned}, {doc_a, doc_b})
        self.assertTrue(all(r.message_id == msg_id for r in returned))
        self.assertTrue(all(r.is_clicked is True for r in returned))
        self.assertTrue(all(r.is_cited is None for r in returned))

    def test_cited_numbers_count_from_one_in_the_docs_order(self):
        msg_id, _ = self._add_message("chat", datetime.now())
        doc_a, doc_b = uuid.uuid4(), uuid.uuid4()

        queries.write_returned_docs(
            msg_id, [_enhanced_slice(doc_a), _enhanced_slice(doc_b)], cited={1, 7}
        )

        cited = {r.document_id: r.is_cited for r in self._all(ReturnedDocument)}
        self.assertEqual(cited, {doc_a: True, doc_b: False})


class TestWriteFiltersSearch(DataCollectionQueriesTestBase):
    def test_writes_sdg_and_source_filters(self):
        msg_id, _ = self._add_message("search", datetime.now())

        queries.write_filters_search(msg_id, [3, 7], ["corpus_a"])

        rows = self._all(FilterUsedInQuery)
        values = sorted((r.filter_type, r.filter_value) for r in rows)
        self.assertEqual(values, [("sdg", "3"), ("sdg", "7"), ("source", "corpus_a")])
        self.assertTrue(all(r.message_id == msg_id for r in rows))

    def test_none_filters_write_nothing(self):
        msg_id, _ = self._add_message("search", datetime.now())

        queries.write_filters_search(msg_id, None, None)

        self.assertEqual(self._all(FilterUsedInQuery), [])


class TestSyllabusLookups(DataCollectionQueriesTestBase):
    def test_last_syllabus_conversation_id_none_when_no_message(self):
        self.assertIsNone(queries.get_last_syllabus_conversation_id(self.user_id))

    def test_last_syllabus_conversation_id_returns_latest_creation(self):
        now = datetime.now()
        self._add_message("syllabus_creation", now - timedelta(hours=2))
        _, latest_conv = self._add_message(
            "syllabus_creation", now - timedelta(hours=1)
        )
        # newer messages of other features or other users are ignored
        self._add_message("syllabus_feedback", now)
        other_user = uuid.uuid4()
        with self.s_maker() as s:
            s.add(InferredUser(id=other_user))
            s.commit()
        self._add_message("syllabus_creation", now, user_id=other_user)

        self.assertEqual(
            queries.get_last_syllabus_conversation_id(self.user_id), latest_conv
        )

    def test_last_syllabus_id_none_when_no_message(self):
        self._add_message("chat", datetime.now())

        self.assertIsNone(queries.get_last_syllabus_id_for_user(self.user_id))

    def test_last_syllabus_id_includes_feedback_and_updates(self):
        now = datetime.now()
        self._add_message("syllabus_creation", now - timedelta(hours=3))
        update_id, _ = self._add_message(
            "syllabus_user_update", now - timedelta(hours=1)
        )
        self._add_message("syllabus_feedback", now - timedelta(hours=2))
        self._add_message("chat", now)

        self.assertEqual(queries.get_last_syllabus_id_for_user(self.user_id), update_id)

    def test_update_syllabus_retrieved_status_sets_flag(self):
        msg_id, _ = self._add_message("syllabus_creation", datetime.now())

        queries.update_syllabus_retrieved_status(msg_id)

        with self.s_maker() as s:
            self.assertTrue(s.get(ChatMessage, msg_id).is_retrieved_by_user)

    def test_update_syllabus_retrieved_status_unknown_id_is_noop(self):
        msg_id, _ = self._add_message("syllabus_creation", datetime.now())

        queries.update_syllabus_retrieved_status(uuid.uuid4())

        with self.s_maker() as s:
            self.assertFalse(s.get(ChatMessage, msg_id).is_retrieved_by_user)


class TestUpdateReturnedDocumentClick(DataCollectionQueriesTestBase):
    def _answer(self, conversation_id, created_at, *doc_ids):
        msg_id, _ = self._add_message(
            "chat", created_at, conversation_id=conversation_id
        )
        queries.write_returned_docs(msg_id, [_enhanced_slice(d) for d in doc_ids])
        return msg_id

    def _clicks(self):
        return {
            (r.message_id, r.document_id): (r.is_clicked, r.clicked_at)
            for r in self._all(ReturnedDocument)
        }

    def _clicked(self):
        return {key for key, (is_clicked, _) in self._clicks().items() if is_clicked}

    def test_marks_matching_document_clicked(self):
        msg_id, _ = self._add_message("search", datetime.now())
        other_msg_id, _ = self._add_message("search", datetime.now())
        doc_id = uuid.uuid4()
        queries.write_returned_docs(msg_id, [_enhanced_slice(doc_id)])
        queries.write_returned_docs(other_msg_id, [_enhanced_slice(doc_id)])

        self.assertTrue(queries.update_returned_document_click(doc_id, msg_id))

        clicked = {r.message_id: r.is_clicked for r in self._all(ReturnedDocument)}
        self.assertEqual(clicked, {msg_id: True, other_msg_id: False})

    def test_the_click_time_is_set(self):
        doc_id = uuid.uuid4()
        msg_id = self._answer(uuid.uuid4(), datetime.now(), doc_id)

        queries.update_returned_document_click(doc_id, msg_id)

        _, clicked_at = self._clicks()[(msg_id, doc_id)]
        self.assertIsInstance(clicked_at, datetime)

    def test_a_second_click_keeps_the_first_click_time(self):
        doc_id = uuid.uuid4()
        msg_id = self._answer(uuid.uuid4(), datetime.now(), doc_id)
        first = datetime(2027, 1, 15, 10, 0)
        with self.s_maker() as s:
            row = s.query(ReturnedDocument).one()
            row.is_clicked, row.clicked_at = True, first
            s.commit()

        queries.update_returned_document_click(doc_id, msg_id)

        self.assertEqual(self._clicks()[(msg_id, doc_id)], (True, first))

    def test_unknown_document_is_noop(self):
        msg_id, _ = self._add_message("search", datetime.now())
        queries.write_returned_docs(msg_id, [_enhanced_slice(uuid.uuid4())])

        self.assertFalse(queries.update_returned_document_click(uuid.uuid4(), msg_id))

        self.assertFalse(self._all(ReturnedDocument)[0].is_clicked)
        self.assertIsNone(self._all(ReturnedDocument)[0].clicked_at)

    def test_by_thread_the_latest_answer_that_returned_the_document(self):
        thread, doc_id, now = uuid.uuid4(), uuid.uuid4(), datetime.now()
        self._answer(thread, now - timedelta(minutes=3), doc_id)
        latest = self._answer(thread, now - timedelta(minutes=2), doc_id)
        self._answer(thread, now - timedelta(minutes=1), uuid.uuid4())
        self._answer(uuid.uuid4(), now, doc_id)

        self.assertTrue(
            queries.update_returned_document_click(doc_id, thread_id=thread)
        )

        self.assertEqual(self._clicked(), {(latest, doc_id)})

    def test_a_stale_message_id_falls_back_to_its_thread(self):
        thread, doc_id, now = uuid.uuid4(), uuid.uuid4(), datetime.now()
        earlier = self._answer(thread, now - timedelta(minutes=1), doc_id)
        last = self._answer(thread, now, uuid.uuid4())

        # the document came from an earlier answer, the click names the last one
        self.assertTrue(queries.update_returned_document_click(doc_id, last))

        self.assertEqual(self._clicked(), {(earlier, doc_id)})

    def test_the_message_id_wins_when_it_matches(self):
        thread, doc_id, now = uuid.uuid4(), uuid.uuid4(), datetime.now()
        earlier = self._answer(thread, now - timedelta(minutes=1), doc_id)
        self._answer(thread, now, doc_id)

        queries.update_returned_document_click(doc_id, earlier, thread)

        self.assertEqual(self._clicked(), {(earlier, doc_id)})

    def test_the_thread_wins_over_a_stale_message_of_another_thread(self):
        thread, doc_id, now = uuid.uuid4(), uuid.uuid4(), datetime.now()
        in_thread = self._answer(thread, now - timedelta(minutes=1), doc_id)
        other = self._answer(uuid.uuid4(), now, uuid.uuid4())
        self._answer(uuid.uuid4(), now, doc_id)

        queries.update_returned_document_click(doc_id, other, thread)

        self.assertEqual(self._clicked(), {(in_thread, doc_id)})

    def test_nothing_matches(self):
        thread, doc_id = uuid.uuid4(), uuid.uuid4()
        self._answer(thread, datetime.now(), uuid.uuid4())

        for message_id, thread_id in (
            (None, thread),
            (uuid.uuid4(), None),
            (None, uuid.uuid4()),
            (None, None),
        ):
            with self.subTest(message_id=message_id, thread_id=thread_id):
                self.assertFalse(
                    queries.update_returned_document_click(
                        doc_id, message_id, thread_id
                    )
                )
        self.assertEqual(self._clicked(), set())


class TestGetCurrentDataCollectionCampaign(DataCollectionQueriesTestBase):
    def _add_campaign(self, end_at: datetime, is_active: bool = True):
        campaign_id = uuid.uuid4()
        with self.s_maker() as s:
            s.add(
                DataCollectionCampaignManagement(
                    id=campaign_id, is_active=is_active, end_at=end_at
                )
            )
            s.commit()
        return campaign_id

    def test_no_campaign(self):
        self.assertIsNone(queries.get_current_data_collection_campaign())

    def test_only_ended_campaigns(self):
        self._add_campaign(datetime(2000, 1, 1))

        self.assertIsNone(queries.get_current_data_collection_campaign())

    def test_returns_earliest_ending_active_campaign(self):
        self._add_campaign(datetime(2000, 1, 1))
        self._add_campaign(datetime(2999, 1, 1))
        soonest = self._add_campaign(datetime(2998, 1, 1))

        campaign = queries.get_current_data_collection_campaign()

        self.assertIsNotNone(campaign)
        self.assertEqual(campaign.id, soonest)

    def test_an_inactive_campaign_does_not_hide_an_active_one(self):
        self._add_campaign(datetime(2998, 1, 1), is_active=False)
        active = self._add_campaign(datetime(2999, 1, 1))

        self.assertEqual(queries.get_current_data_collection_campaign().id, active)

    def test_only_inactive_campaigns(self):
        self._add_campaign(datetime(2999, 1, 1), is_active=False)

        self.assertIsNone(queries.get_current_data_collection_campaign())
