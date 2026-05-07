"""Postgres persistence for approval workflow state.

Only the `pending_approvals` table lives here. LangGraph checkpoint
state is managed by AsyncPostgresSaver in checkpointer.py.
"""
from __future__ import annotations

import json
from typing import Any

import asyncpg

from agency.config import Settings

_pool: asyncpg.Pool | None = None
_initialized: bool = False

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS pending_approvals (
    thread_id          text PRIMARY KEY,
    pod                text        NOT NULL,
    task_id            text        NOT NULL,
    supervisor_reasoning text      NOT NULL,
    flagged_concerns   jsonb       NOT NULL,
    artifact_summary   text        NOT NULL,
    transcript_link    text        NOT NULL,
    created_at         timestamptz NOT NULL DEFAULT now(),
    resolved_at        timestamptz,
    resolution         text
);
"""

_UPSERT = """
INSERT INTO pending_approvals
    (thread_id, pod, task_id, supervisor_reasoning,
     flagged_concerns, artifact_summary, transcript_link)
VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7)
ON CONFLICT (thread_id) DO UPDATE SET
    supervisor_reasoning = EXCLUDED.supervisor_reasoning,
    flagged_concerns     = EXCLUDED.flagged_concerns,
    artifact_summary     = EXCLUDED.artifact_summary,
    transcript_link      = EXCLUDED.transcript_link;
"""


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        settings = Settings()
        _pool = await asyncpg.create_pool(str(settings.postgres_url))
    return _pool


async def _ensure_schema(pool: asyncpg.Pool) -> None:
    global _initialized
    if _initialized:
        return
    async with pool.acquire() as conn:
        await conn.execute(_CREATE_TABLE)
    _initialized = True


async def persist_pending_approval(
    *,
    thread_id: str,
    pod: str,
    task_id: str,
    supervisor_reasoning: str,
    flagged_concerns: list[str],
    artifact_summary: str,
    transcript_link: str,
) -> None:
    pool = await get_pool()
    await _ensure_schema(pool)
    async with pool.acquire() as conn:
        await conn.execute(
            _UPSERT,
            thread_id,
            pod,
            task_id,
            supervisor_reasoning,
            json.dumps(flagged_concerns),
            artifact_summary,
            transcript_link,
        )


async def fetch_unresolved_approval_transcript_ids() -> set[str]:
    """Return transcript_link values for all unresolved pending_approvals rows."""
    pool = await get_pool()
    await _ensure_schema(pool)
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT transcript_link FROM pending_approvals WHERE resolved_at IS NULL"
        )
    return {row["transcript_link"] for row in rows}


async def close_pool() -> None:
    """Gracefully close the connection pool. Call on shutdown or between tests."""
    global _pool, _initialized
    if _pool is not None:
        await _pool.close()
        _pool = None
    _initialized = False


def _set_pool_for_test(pool: asyncpg.Pool | None) -> None:
    """Test helper: inject a pre-created pool and bypass lazy init."""
    global _pool, _initialized
    _pool = pool
    _initialized = False


def _get_state() -> dict[str, Any]:
    """Test helper: inspect module state."""
    return {"pool": _pool, "initialized": _initialized}
