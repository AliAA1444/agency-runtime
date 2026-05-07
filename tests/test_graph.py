"""Tests for the LangGraph agency graph wiring and routing."""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from agency.circuit_breakers import InMemoryShiftBudget
from agency.graph import build_agency_graph, default_invoke_config
from agency.state import Task
from agency.supervisor import set_shift_budget


def _make_task(
    pod: str,
    task_id: str = "t1",
    force_decision: str | None = None,
) -> Task:
    payload: dict[str, object] = {}
    if force_decision is not None:
        payload["force_decision"] = force_decision
    return Task(task_id=task_id, pod=pod, payload=payload, priority=5)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _supervisor_budget() -> None:
    """Wire the supervisor runtime singleton for every test."""
    set_shift_budget(InMemoryShiftBudget(limit=10_000_000))


@pytest.fixture
def graph_and_saver() -> tuple[Any, InMemorySaver]:
    saver = InMemorySaver()
    return build_agency_graph(saver), saver


@pytest.fixture
def pod_a_mocked(monkeypatch: Any) -> None:  # type: ignore[return]
    """Initialise Pod A runtime and mock I/O so graph-level tests stay fast."""
    import agency.pods.pod_a.runtime as rt
    from agency.pods.pod_a.transcripts import InMemoryTranscriptStore

    prev_sb, prev_ts = rt._shift_budget, rt._transcript_store
    rt.set_shift_budget(InMemoryShiftBudget(10_000_000))
    rt.set_transcript_store(InMemoryTranscriptStore())
    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=[]))
    yield
    rt._shift_budget = prev_sb
    rt._transcript_store = prev_ts


@pytest.fixture
def pod_b_mocked(monkeypatch: Any) -> None:  # type: ignore[return]
    """Initialise Pod B runtime and mock I/O so graph-level tests stay fast."""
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


class TestRouting:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("pod", ["A", "B", "C", "D"])
    async def test_routes_to_correct_pod(
        self, pod: str, pod_a_mocked: None, monkeypatch: Any
    ) -> None:
        persist_mock = AsyncMock()
        monkeypatch.setattr(
            "agency.supervisor.human_gate.persist_pending_approval", persist_mock
        )
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config(f"route-{pod}")
        # Force APPROVE so Pod C / D don't escalate; we're testing routing only.
        task = _make_task(pod, force_decision="APPROVE")
        state = await graph.ainvoke({"task": task}, cfg)
        assert state["pod_output"].pod == pod


class TestApprovePath:
    @pytest.mark.asyncio
    async def test_approve_completes_without_error(
        self, pod_a_mocked: None
    ) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("approve-1")
        # Use force_decision so the Supervisor doesn't call the real LLM
        task = _make_task("A", force_decision="APPROVE")
        state = await graph.ainvoke({"task": task}, cfg)
        assert state.get("error") is None
        snap = await graph.aget_state(cfg)
        assert snap.next == ()


class TestRejectPath:
    @pytest.mark.asyncio
    async def test_reject_sets_error_field(self) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("reject-1")
        task = _make_task("B", force_decision="REJECT")
        state = await graph.ainvoke({"task": task}, cfg)
        assert state.get("error") == "rejected_by_supervisor"
        snap = await graph.aget_state(cfg)
        assert snap.next == ()


class TestEscalatePath:
    @pytest.mark.asyncio
    async def test_escalate_interrupts_at_human_gate(
        self, monkeypatch: Any
    ) -> None:
        persist_mock = AsyncMock()
        monkeypatch.setattr(
            "agency.supervisor.human_gate.persist_pending_approval", persist_mock
        )
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("escalate-1")
        task = _make_task("D", force_decision="ESCALATE")
        await graph.ainvoke({"task": task}, cfg)
        snap = await graph.aget_state(cfg)
        assert snap.next == ("human_gate",)

    @pytest.mark.asyncio
    async def test_resume_with_approve_completes(self, monkeypatch: Any) -> None:
        persist_mock = AsyncMock()
        monkeypatch.setattr(
            "agency.supervisor.human_gate.persist_pending_approval", persist_mock
        )
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("resume-approve")
        task = _make_task("D", force_decision="ESCALATE")
        await graph.ainvoke({"task": task}, cfg)
        # Resume with approved via Command
        state = await graph.ainvoke(Command(resume="approved"), cfg)
        assert state.get("error") is None
        snap = await graph.aget_state(cfg)
        assert snap.next == ()

    @pytest.mark.asyncio
    async def test_resume_with_reject_sets_error(self, monkeypatch: Any) -> None:
        persist_mock = AsyncMock()
        monkeypatch.setattr(
            "agency.supervisor.human_gate.persist_pending_approval", persist_mock
        )
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("resume-reject")
        task = _make_task("D", force_decision="ESCALATE")
        await graph.ainvoke({"task": task}, cfg)
        state = await graph.ainvoke(Command(resume="rejected"), cfg)
        assert state.get("error") == "rejected_by_supervisor"


class TestRecursionLimit:
    @pytest.mark.asyncio
    async def test_low_limit_raises_graph_recursion_error(self, pod_a_mocked: None) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = {"configurable": {"thread_id": "recursion-low"}, "recursion_limit": 1}
        task = _make_task("A", force_decision="APPROVE")
        with pytest.raises(GraphRecursionError):
            await graph.ainvoke({"task": task}, cfg)

    @pytest.mark.asyncio
    async def test_default_config_succeeds(self, pod_a_mocked: None) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("recursion-ok")
        task = _make_task("A", force_decision="APPROVE")
        state = await graph.ainvoke({"task": task}, cfg)
        assert state.get("error") is None
