import unittest
import uuid
from datetime import datetime, timedelta
from unittest.mock import patch

from welearn_database.data.models import Feature, InferredUser, Thread

from src.app.chat.infra import queries
from src.app.tests.data_collection.sqlite_db import make_sqlite_session_maker


class ChatTitleTests(unittest.TestCase):
    def test_one_line_without_extra_spaces(self):
        self.assertEqual(
            queries.chat_title("  Clean\n\twater   now? "), "Clean water now?"
        )

    def test_long_question_is_cut(self):
        title = queries.chat_title("word " * 40)

        self.assertEqual(len(title), queries.TITLE_MAX_LENGTH)
        self.assertTrue(title.endswith("…"))

    def test_blank_question_has_no_title(self):
        self.assertIsNone(queries.chat_title(" \n "))


class ChatThreadQueriesTests(unittest.TestCase):
    def setUp(self):
        self.engine, self.s_maker = make_sqlite_session_maker()
        patcher = patch("src.app.chat.infra.queries.session_maker", self.s_maker)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.engine.dispose)

        self.user_a, self.user_b = uuid.uuid4(), uuid.uuid4()
        with self.s_maker() as s:
            s.add_all(Feature(title=title) for title in ("chat", "microlearning"))
            s.add_all(InferredUser(id=u) for u in (self.user_a, self.user_b))
            s.commit()

    def _thread(self, thread_id):
        with self.s_maker() as s:
            return s.get(Thread, thread_id)

    def _set_updated_at(self, thread_id, when):
        with self.s_maker() as s:
            s.get(Thread, thread_id).updated_at = when
            s.commit()

    def test_first_message_creates_the_chat_with_its_title(self):
        thread_id = uuid.uuid4()

        queries.touch_chat_thread_sync(thread_id, self.user_a, "First question")

        thread = self._thread(thread_id)
        self.assertEqual(thread.inferred_user_id, self.user_a)
        self.assertEqual(thread.title, "First question")
        with self.s_maker() as s:
            self.assertEqual(s.get(Feature, thread.feature_id).title, "chat")

    def test_next_message_keeps_the_title_and_moves_updated_at(self):
        thread_id = uuid.uuid4()
        queries.touch_chat_thread_sync(thread_id, self.user_a, "First question")
        old = datetime(2026, 1, 1)
        self._set_updated_at(thread_id, old)

        queries.touch_chat_thread_sync(thread_id, self.user_a, "Second question")

        thread = self._thread(thread_id)
        self.assertEqual(thread.title, "First question")
        self.assertGreater(thread.updated_at, old)

    def test_missing_chat_feature_raises(self):
        with self.s_maker() as s:
            s.query(Feature).filter(Feature.title == "chat").delete()
            s.commit()

        with self.assertRaises(LookupError):
            queries.touch_chat_thread_sync(uuid.uuid4(), self.user_a, "q")

    def test_list_is_the_users_chats_latest_first(self):
        older, newer, other = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        queries.touch_chat_thread_sync(older, self.user_a, "older")
        queries.touch_chat_thread_sync(newer, self.user_a, "newer")
        queries.touch_chat_thread_sync(other, self.user_b, "someone else")
        now = datetime.now()
        self._set_updated_at(older, now - timedelta(hours=1))
        self._set_updated_at(newer, now)

        rows = queries.list_chat_threads_sync(self.user_a, limit=50, offset=0)

        self.assertEqual(
            [(r[0], r[1]) for r in rows], [(newer, "newer"), (older, "older")]
        )
        self.assertEqual(queries.latest_chat_thread_sync(self.user_a), newer)

    def test_list_pages(self):
        ids = [uuid.uuid4() for _ in range(3)]
        now = datetime.now()
        for i, thread_id in enumerate(ids):
            queries.touch_chat_thread_sync(thread_id, self.user_a, str(i))
            self._set_updated_at(thread_id, now - timedelta(minutes=i))

        rows = queries.list_chat_threads_sync(self.user_a, limit=1, offset=1)

        self.assertEqual([r[0] for r in rows], [ids[1]])

    def test_list_leaves_out_other_features(self):
        with self.s_maker() as s:
            microlearning = (
                s.query(Feature.id).filter(Feature.title == "microlearning").scalar()
            )
            s.add(Thread(inferred_user_id=self.user_a, feature_id=microlearning))
            s.commit()

        self.assertEqual(queries.list_chat_threads_sync(self.user_a, 50, 0), [])
        self.assertIsNone(queries.latest_chat_thread_sync(self.user_a))

    def test_delete_only_the_users_own_chat(self):
        thread_id = uuid.uuid4()
        queries.touch_chat_thread_sync(thread_id, self.user_a, "q")

        self.assertFalse(queries.delete_chat_thread_sync(self.user_b, thread_id))
        self.assertIsNotNone(self._thread(thread_id))

        self.assertTrue(queries.delete_chat_thread_sync(self.user_a, thread_id))
        self.assertIsNone(self._thread(thread_id))
        self.assertFalse(queries.delete_chat_thread_sync(self.user_a, thread_id))

    def test_delete_all_the_users_chats_and_nothing_else(self):
        own_chats = [uuid.uuid4(), uuid.uuid4()]
        for thread_id in own_chats:
            queries.touch_chat_thread_sync(thread_id, self.user_a, "q")
        other_users_chat = uuid.uuid4()
        queries.touch_chat_thread_sync(other_users_chat, self.user_b, "q")
        # a thread of the same user under another feature
        other_feature_thread = uuid.uuid4()
        with self.s_maker() as s:
            microlearning = (
                s.query(Feature.id).filter(Feature.title == "microlearning").scalar()
            )
            s.add(
                Thread(
                    id=other_feature_thread,
                    inferred_user_id=self.user_a,
                    feature_id=microlearning,
                )
            )
            s.commit()

        self.assertEqual(queries.delete_chat_threads_sync(self.user_a), 2)

        for thread_id in own_chats:
            self.assertIsNone(self._thread(thread_id))
        self.assertIsNotNone(self._thread(other_users_chat))
        self.assertIsNotNone(self._thread(other_feature_thread))
        self.assertEqual(queries.delete_chat_threads_sync(self.user_a), 0)


if __name__ == "__main__":
    unittest.main()
