"""
The chat agent's memory: the LangGraph checkpoints in the `agent_related` schema.

One connection pool per process, opened at startup (`open_agent_memory`). Each
caller gets its own checkpointer on that pool (`agent_memory`): a checkpointer
is cheap, and it serialises its operations behind its own lock, so sharing one
between requests would make them wait for each other. A checkpointer borrows a
connection for each read or write only, so a streamed answer holds none.
"""

from typing import Optional, cast

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

_pool: Optional[AsyncConnectionPool[AsyncConnection[DictRow]]] = None


async def _use_agent_schema(conn: AsyncConnection[DictRow]) -> None:
    await conn.execute("SET search_path TO agent_related")


async def open_agent_memory(conninfo: str, max_size: int) -> None:
    """Opens the pool. No connection is made before the first chat needs one."""
    global _pool
    _pool = AsyncConnectionPool(
        conninfo,
        min_size=0,
        max_size=max_size,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        configure=_use_agent_schema,
        # a connection closed by the server while idle is replaced, not handed out
        check=AsyncConnectionPool.check_connection,
        # how long a request waits for a connection before a 503
        timeout=10,
        open=False,
    )
    await _pool.open()


async def close_agent_memory() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def agent_memory() -> AsyncPostgresSaver:
    """A checkpointer on the pool, for one request."""
    if _pool is None:
        raise RuntimeError("The agent memory is not open (open_agent_memory).")
    return AsyncPostgresSaver(cast(AsyncConnectionPool, _pool))
