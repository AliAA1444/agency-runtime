"""Postgres checkpointer integration tests.

Requires Docker (testcontainers spins up a postgres:16-alpine container).
Skipped automatically when Docker is unavailable.
"""
from __future__ import annotations

import shutil

import pytest

testcontainers = pytest.importorskip("testcontainers")

from testcontainers.postgres import PostgresContainer  # noqa: E402

from agency.checkpointer import list_paused_threads, setup_checkpointer  # noqa: E402
from agency.graph import build_agency_graph, default_invoke_config  # noqa: E402
from agency.state import Task  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None,
    reason="Docker not available",
)


def _make_escalate_task(thread_id: str) -> tuple[Task, dict[str, object]]:
    task = Task(task_id=thread_id, pod="D", payload={}, priority=5)
    cfg = default_invoke_config(thread_id)
    return task, cfg


@pytest.fixture(scope="module")
def postgres_dsn() -> str:
    with PostgresContainer("postgres:16-alpine", driver=None) as pg:
        host = pg.get_container_host_ip()
        port = pg.get_exposed_port(5432)
        yield f"postgresql://{pg.username}:{pg.password}@{host}:{port}/{pg.dbname}"


@pytest.mark.asyncio
async def test_paused_thread_survives_saver_restart(postgres_dsn: str) -> None:
    thread_id = "persist-test-1"
    task, cfg = _make_escalate_task(thread_id)

    # --- first saver lifetime: run to interrupt ---
    async with setup_checkpointer(postgres_dsn) as saver1:
        graph1 = build_agency_graph(saver1)
        await graph1.ainvoke({"task": task}, cfg)
        snap1 = await graph1.aget_state(cfg)
        assert snap1.next == ("human_gate",), "graph should be interrupted before human_gate"

    # --- second saver lifetime: verify persistence ---
    async with setup_checkpointer(postgres_dsn) as saver2:
        graph2 = build_agency_graph(saver2)

        snap2 = await graph2.aget_state(cfg)
        assert snap2.next == ("human_gate",), "interrupted state must survive saver restart"
        assert snap2.values["task"].task_id == thread_id

        paused = await list_paused_threads(saver2)
        assert thread_id in paused, f"{thread_id!r} should appear in paused-thread list"

        # Resume and complete
        await graph2.aupdate_state(cfg, {"human_decision": "APPROVE"})
        state = await graph2.ainvoke(None, cfg)
        assert state.get("error") is None


@pytest.mark.asyncio
async def test_setup_is_idempotent(postgres_dsn: str) -> None:
    """setup() called twice on the same DB must not raise."""
    async with setup_checkpointer(postgres_dsn) as _:
        pass
    async with setup_checkpointer(postgres_dsn) as _:
        pass
