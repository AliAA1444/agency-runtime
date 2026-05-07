"""Integration tests for src/agency/db.py.

Requires Docker (testcontainers). Skipped when Docker is unavailable.
"""
from __future__ import annotations

import json
import shutil

import pytest

testcontainers = pytest.importorskip("testcontainers")

import asyncpg  # noqa: E402
from testcontainers.postgres import PostgresContainer  # noqa: E402

import agency.db as db_module  # noqa: E402
from agency.db import (  # noqa: E402
    _set_pool_for_test,
    close_pool,
    persist_pending_approval,
)

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None,
    reason="Docker not available",
)


@pytest.fixture(scope="module")
def postgres_dsn() -> str:  # type: ignore[return]
    with PostgresContainer("postgres:16-alpine", driver=None) as pg:
        host = pg.get_container_host_ip()
        port = pg.get_exposed_port(5432)
        yield f"postgresql://{pg.username}:{pg.password}@{host}:{port}/{pg.dbname}"


@pytest.fixture(autouse=True)
async def fresh_pool(postgres_dsn: str) -> None:  # type: ignore[return]
    """Reset the module-level pool before each test so tests are independent."""
    await close_pool()
    pool = await asyncpg.create_pool(postgres_dsn)
    _set_pool_for_test(pool)
    yield
    await close_pool()


_SAMPLE = dict(
    thread_id="thread-001",
    pod="B",
    task_id="task-001",
    supervisor_reasoning="Patch touches auth flow",
    flagged_concerns=["modifies session handling"],
    artifact_summary="1 patch: auth.py (SQL injection)",
    transcript_link="/transcripts/tx-001",
)


@pytest.mark.asyncio
async def test_persist_creates_table_and_row() -> None:
    await persist_pending_approval(**_SAMPLE)

    pool = await db_module.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM pending_approvals WHERE thread_id = $1", "thread-001"
        )
    assert row is not None
    assert row["pod"] == "B"
    assert row["task_id"] == "task-001"
    assert row["supervisor_reasoning"] == "Patch touches auth flow"
    concerns = json.loads(row["flagged_concerns"])
    assert concerns == ["modifies session handling"]
    assert row["transcript_link"] == "/transcripts/tx-001"


@pytest.mark.asyncio
async def test_persist_is_idempotent_upsert() -> None:
    await persist_pending_approval(**_SAMPLE)
    updated = dict(
        _SAMPLE,
        supervisor_reasoning="Updated reasoning after re-review",
        flagged_concerns=[],
    )
    await persist_pending_approval(**updated)

    pool = await db_module.get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM pending_approvals WHERE thread_id = $1", "thread-001"
        )
    assert len(rows) == 1
    assert rows[0]["supervisor_reasoning"] == "Updated reasoning after re-review"
    assert json.loads(rows[0]["flagged_concerns"]) == []


@pytest.mark.asyncio
async def test_multiple_threads_stored_independently() -> None:
    sample_2 = dict(_SAMPLE, thread_id="thread-002", pod="D")
    await persist_pending_approval(**_SAMPLE)
    await persist_pending_approval(**sample_2)

    pool = await db_module.get_pool()
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT count(*) FROM pending_approvals")
    assert count == 2


@pytest.mark.asyncio
async def test_table_created_idempotently() -> None:
    """Calling persist twice must not raise due to table already existing."""
    await persist_pending_approval(**_SAMPLE)
    sample_2 = dict(_SAMPLE, thread_id="thread-003")
    await persist_pending_approval(**sample_2)
