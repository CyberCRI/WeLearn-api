import unittest
from unittest import mock

from src.app.chat.infra import agent_memory

MODULE = "src.app.chat.infra.agent_memory"


class AgentMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        patcher = mock.patch(f"{MODULE}.AsyncConnectionPool")
        self.pool_cls = patcher.start()
        self.addCleanup(patcher.stop)
        self.pool = self.pool_cls.return_value
        self.pool.open = mock.AsyncMock()
        self.pool.close = mock.AsyncMock()
        self.addAsyncCleanup(agent_memory.close_agent_memory)

    def test_is_unusable_before_it_is_opened(self):
        with self.assertRaises(RuntimeError):
            agent_memory.agent_memory()

    async def test_opens_one_pool_in_the_agent_schema(self):
        await agent_memory.open_agent_memory("host=db", max_size=4)

        args, kwargs = self.pool_cls.call_args
        self.assertEqual(args, ("host=db",))
        self.assertEqual(kwargs["min_size"], 0)
        self.assertEqual(kwargs["max_size"], 4)
        self.assertTrue(kwargs["kwargs"]["autocommit"])
        self.assertIs(kwargs["configure"], agent_memory._use_agent_schema)
        self.assertFalse(kwargs["open"])
        self.pool.open.assert_awaited_once()

    async def test_each_checkpointer_uses_the_pool(self):
        await agent_memory.open_agent_memory("host=db", max_size=4)

        first, second = agent_memory.agent_memory(), agent_memory.agent_memory()

        self.assertIs(first.conn, self.pool)
        self.assertIs(second.conn, self.pool)
        # one per request: a checkpointer serialises its operations behind its lock
        self.assertIsNot(first, second)

    async def test_close_closes_the_pool_and_forgets_it(self):
        await agent_memory.open_agent_memory("host=db", max_size=4)

        await agent_memory.close_agent_memory()

        self.pool.close.assert_awaited_once()
        with self.assertRaises(RuntimeError):
            agent_memory.agent_memory()

    async def test_close_without_a_pool_does_nothing(self):
        await agent_memory.close_agent_memory()

        self.pool.close.assert_not_awaited()

    async def test_a_new_connection_reads_the_agent_schema(self):
        conn = mock.Mock(execute=mock.AsyncMock())

        await agent_memory._use_agent_schema(conn)

        conn.execute.assert_awaited_once_with("SET search_path TO agent_related")
