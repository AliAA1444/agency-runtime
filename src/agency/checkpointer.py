"""Postgres checkpointer lifecycle and utilities."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


@asynccontextmanager
async def setup_checkpointer(postgres_url: str) -> AsyncIterator[AsyncPostgresSaver]:
    """Async context manager that provisions and tears down an AsyncPostgresSaver."""
    async with AsyncPostgresSaver.from_conn_string(postgres_url) as saver:
        await saver.setup()
        yield saver


async def list_paused_threads(saver: AsyncPostgresSaver) -> list[str]:
    """Return thread_ids whose latest checkpoint has pending (interrupted) next-nodes.

    Detects interrupted state via 'branch:' keys in channel_values, which LangGraph
    writes when a conditional edge is pending. alist(None) returns all checkpoints
    across all threads, latest-step first per thread.
    """
    seen: dict[str, bool] = {}
    async for tup in saver.alist(None):
        configurable = tup.config.get("configurable") or {}
        thread_id = str(configurable.get("thread_id", ""))
        if not thread_id or thread_id in seen:
            continue
        has_pending = any(
            k.startswith("branch:") for k in tup.checkpoint["channel_values"]
        )
        seen[thread_id] = has_pending
    return [tid for tid, paused in seen.items() if paused]
