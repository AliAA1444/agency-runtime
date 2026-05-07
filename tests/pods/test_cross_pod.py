"""Tests for cross-pod task queue and handoff."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agency.circuit_breakers import InMemoryShiftBudget
from agency.graph import build_agency_graph, default_invoke_config
from agency.pods.cross_pod import InMemoryTaskQueue, emit_follow_up
from agency.state import Task
from agency.supervisor import set_shift_budget
from tests.pods.conftest import (
    make_candidate,
    make_debate_outcome,
    make_triage_verdict,
)


@pytest.fixture(autouse=True)
def _supervisor_budget() -> None:
    set_shift_budget(InMemoryShiftBudget(limit=10_000_000))

# ---------------------------------------------------------------------------
# InMemoryTaskQueue
# ---------------------------------------------------------------------------


async def test_in_memory_queue_enqueue_returns_id() -> None:
    queue = InMemoryTaskQueue()
    await queue.setup()
    follow_up_id = await emit_follow_up(
        origin_task_id="task-1",
        origin_pod="A",
        target_pod="B",
        payload={"target_repo": "owner/repo"},
        priority=7,
        reason="Pod A Director flagged security concern",
        queue=queue,
    )
    assert len(follow_up_id) > 0
    tasks = queue.pending()
    assert len(tasks) == 1
    t = tasks[0]
    assert t.origin_task_id == "task-1"
    assert t.target_pod == "B"
    assert t.priority == 7


async def test_in_memory_queue_multiple_enqueues() -> None:
    queue = InMemoryTaskQueue()
    await emit_follow_up(
        origin_task_id="t1",
        origin_pod="A",
        target_pod="B",
        payload={},
        priority=5,
        reason="first",
        queue=queue,
    )
    await emit_follow_up(
        origin_task_id="t1",
        origin_pod="A",
        target_pod="C",
        payload={},
        priority=3,
        reason="second",
        queue=queue,
    )
    assert len(queue.pending()) == 2


# ---------------------------------------------------------------------------
# Pod A → cross-pod handoff integration
# ---------------------------------------------------------------------------


async def test_pod_a_emits_follow_up_when_quality_report_has_suggestion(
    monkeypatch, inmemory_runtime
) -> None:
    """QualityReport with follow_up_suggestion → emit_follow_up called once."""
    from agency.state import QualityReport

    candidate = make_candidate("owner/repo")
    verdict = make_triage_verdict()

    report = QualityReport(
        task_id="t1",
        project="owner/repo",
        quality_score=0.8,
        supervisor_recommended_action="APPROVE",
        follow_up_suggestion={
            "target_pod": "B",
            "payload": {"target_repo": "owner/repo"},
            "priority": 8,
            "reason": "Director suspects security issue",
        },
    )

    # make_debate_outcome builds one with a stub QualityReport; override artifact
    from agency.state import DebateOutcome

    debate = DebateOutcome(
        candidate_full_name="owner/repo",
        rounds=[],
        converged=True,
        fatal_unresolved=False,
        artifact=report,
        deferred=False,
        tokens_consumed=30,
    )

    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=[candidate]))
    monkeypatch.setattr("agency.pods.pod_a.main.triage_candidate", AsyncMock(return_value=verdict))
    monkeypatch.setattr("agency.pods.pod_a.main.run_debate", AsyncMock(return_value=debate))

    import agency.pods.pod_a.runtime as rt_a

    queue = InMemoryTaskQueue()
    rt_a.set_task_queue(queue)
    try:
        graph = build_agency_graph(InMemorySaver())
        cfg = default_invoke_config("cross-pod-test")
        task = Task(
            task_id="t1",
            pod="A",
            payload={"focus_area": "ml-tooling", "force_decision": "APPROVE"},
            priority=5,
            daily_token_budget=500_000,
        )
        await graph.ainvoke({"task": task}, cfg)
    finally:
        rt_a.set_task_queue(None)  # type: ignore[arg-type]

    pending = queue.pending()
    assert len(pending) == 1
    assert pending[0].target_pod == "B"
    assert pending[0].origin_task_id == "t1"


async def test_pod_a_no_follow_up_when_suggestion_absent(
    monkeypatch, inmemory_runtime
) -> None:
    """QualityReport without follow_up_suggestion → no enqueue."""
    candidate = make_candidate()
    verdict = make_triage_verdict()
    debate = make_debate_outcome()  # artifact has follow_up_suggestion=None by default

    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=[candidate]))
    monkeypatch.setattr("agency.pods.pod_a.main.triage_candidate", AsyncMock(return_value=verdict))
    monkeypatch.setattr("agency.pods.pod_a.main.run_debate", AsyncMock(return_value=debate))

    import agency.pods.pod_a.runtime as rt_a

    queue = InMemoryTaskQueue()
    rt_a.set_task_queue(queue)
    try:
        graph = build_agency_graph(InMemorySaver())
        cfg = default_invoke_config("cross-pod-no-followup")
        task = Task(
            task_id="t2",
            pod="A",
            payload={"focus_area": "ml-tooling", "force_decision": "APPROVE"},
            priority=5,
            daily_token_budget=500_000,
        )
        await graph.ainvoke({"task": task}, cfg)
    finally:
        rt_a.set_task_queue(None)  # type: ignore[arg-type]

    assert len(queue.pending()) == 0
