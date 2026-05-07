"""Postgres checkpointer integration tests.

Requires Docker (testcontainers spins up a postgres:16-alpine container).
Skipped automatically when Docker is unavailable.
"""
from __future__ import annotations

import shutil
from typing import Any
from unittest.mock import AsyncMock

import pytest

testcontainers = pytest.importorskip("testcontainers")

from langgraph.types import Command  # noqa: E402
from testcontainers.postgres import PostgresContainer  # noqa: E402

from agency.checkpointer import list_paused_threads, setup_checkpointer  # noqa: E402
from agency.circuit_breakers import InMemoryShiftBudget  # noqa: E402
from agency.graph import build_agency_graph, default_invoke_config  # noqa: E402
from agency.state import Task  # noqa: E402
from agency.supervisor import set_shift_budget  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None,
    reason="Docker not available",
)


def _make_escalate_task(thread_id: str) -> tuple[Task, dict[str, object]]:
    task = Task(
        task_id=thread_id,
        pod="D",
        payload={"force_decision": "ESCALATE"},
        priority=5,
    )
    cfg = default_invoke_config(thread_id)
    return task, cfg


@pytest.fixture(scope="module")
def postgres_dsn() -> str:  # type: ignore[return]
    with PostgresContainer("postgres:16-alpine", driver=None) as pg:
        host = pg.get_container_host_ip()
        port = pg.get_exposed_port(5432)
        yield f"postgresql://{pg.username}:{pg.password}@{host}:{port}/{pg.dbname}"


@pytest.fixture(autouse=True)
def _supervisor_budget() -> None:
    set_shift_budget(InMemoryShiftBudget(limit=10_000_000))


@pytest.mark.asyncio
async def test_paused_thread_survives_saver_restart(
    postgres_dsn: str, monkeypatch: Any
) -> None:
    persist_mock = AsyncMock()
    monkeypatch.setattr(
        "agency.supervisor.human_gate.persist_pending_approval", persist_mock
    )

    thread_id = "persist-test-1"
    task, cfg = _make_escalate_task(thread_id)

    # --- first saver lifetime: run to interrupt ---
    async with setup_checkpointer(postgres_dsn) as saver1:
        graph1 = build_agency_graph(saver1)
        await graph1.ainvoke({"task": task}, cfg)
        snap1 = await graph1.aget_state(cfg)
        assert snap1.next == ("human_gate",), "graph should be interrupted at human_gate"

    # --- second saver lifetime: verify persistence ---
    async with setup_checkpointer(postgres_dsn) as saver2:
        graph2 = build_agency_graph(saver2)

        snap2 = await graph2.aget_state(cfg)
        assert snap2.next == ("human_gate",), "interrupted state must survive saver restart"
        assert snap2.values["task"].task_id == thread_id

        paused = await list_paused_threads(saver2)
        assert thread_id in paused, f"{thread_id!r} should appear in paused-thread list"

        # Resume and complete using Command(resume=...)
        state = await graph2.ainvoke(Command(resume="approved"), cfg)
        assert state.get("error") is None


@pytest.mark.asyncio
async def test_setup_is_idempotent(postgres_dsn: str) -> None:
    """setup() called twice on the same DB must not raise."""
    async with setup_checkpointer(postgres_dsn) as _:
        pass
    async with setup_checkpointer(postgres_dsn) as _:
        pass
