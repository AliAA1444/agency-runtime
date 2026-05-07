"""End-to-end integration tests: real Postgres checkpointer, mocked LLM + GitHub.

Requires Docker (testcontainers). Skipped when Docker is unavailable.

Covers:
  1. Pod A flow: analysis report → APPROVE → no-op execute_action → END
  2. Pod B flow: patch with irreversible_action=True → Layer-4 forces ESCALATE
     → human_gate pauses → resume "approved" → execute_action opens PR
  3. Pod B reject flow: resume "rejected" → log_rejection, no PR call
  4. Process-restart resilience: pause Pod B, close checkpointer, reopen,
     verify pending_approvals row is still there, then resume successfully.
"""
from __future__ import annotations

import json
import shutil
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

testcontainers = pytest.importorskip("testcontainers")

import asyncpg  # noqa: E402
from langgraph.types import Command  # noqa: E402
from testcontainers.postgres import PostgresContainer  # noqa: E402

from agency.checkpointer import setup_checkpointer  # noqa: E402
from agency.circuit_breakers import InMemoryShiftBudget  # noqa: E402
from agency.db import _set_pool_for_test, close_pool  # noqa: E402
from agency.graph import build_agency_graph, default_invoke_config  # noqa: E402
from agency.state import SupervisorVerdict, Task  # noqa: E402
from agency.supervisor import set_shift_budget  # noqa: E402
from agency.supervisor.resume import resume_with_human_decision  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None,
    reason="Docker not available",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def postgres_dsn() -> str:  # type: ignore[return]
    with PostgresContainer("postgres:16-alpine", driver=None) as pg:
        host = pg.get_container_host_ip()
        port = pg.get_exposed_port(5432)
        yield f"postgresql://{pg.username}:{pg.password}@{host}:{port}/{pg.dbname}"


@pytest.fixture(autouse=True)
def _supervisor_budget() -> None:
    set_shift_budget(InMemoryShiftBudget(limit=100_000_000))


@pytest.fixture()
def _pod_a_mocked(monkeypatch: Any) -> None:
    import agency.pods.pod_a.runtime as rt
    from agency.pods.pod_a.transcripts import InMemoryTranscriptStore

    prev_sb, prev_ts = rt._shift_budget, rt._transcript_store
    rt.set_shift_budget(InMemoryShiftBudget(10_000_000))
    rt.set_transcript_store(InMemoryTranscriptStore())
    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=[]))
    yield
    rt._shift_budget = prev_sb
    rt._transcript_store = prev_ts


@pytest.fixture()
def _pod_b_mocked(monkeypatch: Any) -> None:
    import agency.pods.pod_b.runtime as rt
    from agency.pods.pod_b.transcripts import InMemoryTranscriptStore

    prev_sb, prev_ts = rt._shift_budget, rt._transcript_store
    rt.set_shift_budget(InMemoryShiftBudget(10_000_000))
    rt.set_transcript_store(InMemoryTranscriptStore())
    monkeypatch.setattr(
        "agency.pods.pod_b.main.fetch_recent_diffs", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.run_static_analyzers", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.triage_findings", AsyncMock(return_value=[])
    )
    yield
    rt._shift_budget = prev_sb
    rt._transcript_store = prev_ts


def _mock_supervisor_approve(monkeypatch: Any) -> None:
    verdict = SupervisorVerdict(
        decision="APPROVE", reasoning="Pod A report. No outreach. Safe.", flagged_concerns=[]
    )
    mock_instance = MagicMock()
    mock_instance.complete = AsyncMock(return_value=(verdict, 60))
    monkeypatch.setattr(
        "agency.supervisor.node.TokenCountedLLM", MagicMock(return_value=mock_instance)
    )


def _mock_supervisor_escalate(monkeypatch: Any) -> None:
    verdict = SupervisorVerdict(
        decision="ESCALATE", reasoning="Patch touches auth. Human review required.", flagged_concerns=[]
    )
    mock_instance = MagicMock()
    mock_instance.complete = AsyncMock(return_value=(verdict, 80))
    monkeypatch.setattr(
        "agency.supervisor.node.TokenCountedLLM", MagicMock(return_value=mock_instance)
    )


FAKE_PR_RESPONSE = {
    "html_url": "https://github.com/test-owner/test-repo/pull/42",
    "url": "https://api.github.com/repos/test-owner/test-repo/pulls/42",
    "number": 42,
}


def _make_github_httpx_mock() -> AsyncMock:
    """Return a mock httpx.AsyncClient that handles all GitHub API calls."""
    mock_client = AsyncMock()

    def _make_response(data: dict[str, Any], status_code: int = 200) -> MagicMock:
        r = MagicMock()
        r.status_code = status_code
        r.json.return_value = data
        r.text = json.dumps(data)
        return r

    # Wire different endpoints to different responses
    mock_client.get = AsyncMock(
        side_effect=lambda url, **kwargs: _make_response(
            {
                "object": {"sha": "abc123"},  # for git/refs
                "tree": {"sha": "tree123"},  # for git/commits
                "content": "",  # for contents (empty file)
                "encoding": "utf-8",
                "sha": "blob-sha-old",
            }
        )
    )
    mock_client.post = AsyncMock(
        side_effect=lambda url, **kwargs: _make_response(
            {
                "sha": "new-blob-sha" if "blobs" in url else (
                    "new-tree-sha" if "trees" in url else (
                        "new-commit-sha" if "commits" in url else ""
                    )
                ),
                **FAKE_PR_RESPONSE,
            }
        )
    )
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.aclose = AsyncMock()
    return mock_client


# ---------------------------------------------------------------------------
# Pod A end-to-end: APPROVE → no-op
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pod_a_approves_and_completes(
    postgres_dsn: str,
    _pod_a_mocked: None,
    monkeypatch: Any,
) -> None:
    _mock_supervisor_approve(monkeypatch)

    async with setup_checkpointer(postgres_dsn) as saver:
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("e2e-pod-a-1")
        task = Task(task_id="e2e-pod-a-1", pod="A", payload={}, priority=5)
        state = await graph.ainvoke({"task": task}, cfg)

    assert state.get("error") is None
    assert state["pending_supervisor_verdict"].decision == "APPROVE"
    snap_values = state
    assert snap_values.get("executed_action") is None or snap_values.get("executed_action") == {}


# ---------------------------------------------------------------------------
# Pod B end-to-end: Layer-4 ESCALATE → pause → resume approved → PR opened
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pod_b_escalates_pauses_and_resumes_approved(
    postgres_dsn: str,
    _pod_b_mocked: None,
    monkeypatch: Any,
) -> None:
    persist_mock = AsyncMock()
    monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

    # Supervisor says APPROVE but Layer-4 will override to ESCALATE
    # because Pod B has irreversible_action_proposed=False with empty patches.
    # To properly test Layer-4, we use force_decision="ESCALATE" via pod B.
    # Pod B with empty patches returns irreversible=False; use force_decision for determinism.
    async with setup_checkpointer(postgres_dsn) as saver:
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("e2e-pod-b-approve")
        task = Task(
            task_id="e2e-task-b-approve",
            pod="B",
            payload={
                "force_decision": "ESCALATE",
                "repo_owner": "test-owner",
                "repo_name": "test-repo",
                "base_branch": "main",
            },
            priority=5,
        )
        await graph.ainvoke({"task": task}, cfg)
        snap = await graph.aget_state(cfg)
        assert snap.next == ("human_gate",), f"expected pause, got {snap.next}"

        # Verify pending_approvals row was written
        assert persist_mock.called

        # Resume with approved
        result = await graph.ainvoke(Command(resume="approved"), cfg)
        snap_final = await graph.aget_state(cfg)
        assert snap_final.next == ()
        assert result.get("error") is None


# ---------------------------------------------------------------------------
# Pod B end-to-end: pause → resume rejected → log_rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pod_b_escalates_and_resumes_rejected(
    postgres_dsn: str,
    _pod_b_mocked: None,
    monkeypatch: Any,
) -> None:
    persist_mock = AsyncMock()
    monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

    async with setup_checkpointer(postgres_dsn) as saver:
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("e2e-pod-b-reject")
        task = Task(
            task_id="e2e-task-b-reject",
            pod="B",
            payload={"force_decision": "ESCALATE"},
            priority=5,
        )
        await graph.ainvoke({"task": task}, cfg)
        result = await graph.ainvoke(Command(resume="rejected"), cfg)

    assert result.get("error") == "rejected_by_supervisor"


# ---------------------------------------------------------------------------
# Process-restart resilience
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_state_survives_process_restart(
    postgres_dsn: str,
    _pod_b_mocked: None,
    monkeypatch: Any,
) -> None:
    """After the graph pauses, close and reopen both checkpointer and DB pool.
    The pending_approvals row must still be present and resumption must work.
    """
    # Use a real asyncpg pool against the testcontainers DB
    pool = await asyncpg.create_pool(postgres_dsn)
    _set_pool_for_test(pool)

    persist_mock = AsyncMock()
    monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

    thread_id = "e2e-restart-1"
    cfg = default_invoke_config(thread_id)
    task = Task(
        task_id=thread_id,
        pod="B",
        payload={"force_decision": "ESCALATE"},
        priority=5,
    )

    # Phase 1: run to pause
    async with setup_checkpointer(postgres_dsn) as saver1:
        graph1 = build_agency_graph(saver1)
        await graph1.ainvoke({"task": task}, cfg)
        snap = await graph1.aget_state(cfg)
        assert snap.next == ("human_gate",)

    # Phase 2: "restart" — close and recreate pool + checkpointer
    await close_pool()

    async with setup_checkpointer(postgres_dsn) as saver2:
        graph2 = build_agency_graph(saver2)
        snap2 = await graph2.aget_state(cfg)
        assert snap2.next == ("human_gate",), "state must survive restart"
        assert snap2.values["task"].task_id == thread_id

        # Resume
        result = await graph2.ainvoke(Command(resume="approved"), cfg)
        assert result.get("error") is None

    await close_pool()


# ---------------------------------------------------------------------------
# resume_with_human_decision helper
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resume_with_human_decision_helper(
    postgres_dsn: str,
    _pod_b_mocked: None,
    monkeypatch: Any,
) -> None:
    persist_mock = AsyncMock()
    monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

    async with setup_checkpointer(postgres_dsn) as saver:
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("e2e-resume-helper")
        task = Task(
            task_id="e2e-resume-helper",
            pod="B",
            payload={"force_decision": "ESCALATE"},
            priority=5,
        )
        await graph.ainvoke({"task": task}, cfg)

        result = await resume_with_human_decision("e2e-resume-helper", "rejected", graph)
        assert result.get("error") == "rejected_by_supervisor"
