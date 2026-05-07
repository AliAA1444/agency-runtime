"""Tests for the LangGraph agency graph wiring and routing."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from agency.graph import build_agency_graph, default_invoke_config
from agency.state import Task


def _make_task(
    pod: str,
    task_id: str = "t1",
    force_decision: str | None = None,
) -> Task:
    payload: dict[str, object] = {}
    if force_decision is not None:
        payload["force_decision"] = force_decision
    return Task(task_id=task_id, pod=pod, payload=payload, priority=5)  # type: ignore[arg-type]


@pytest.fixture
def graph_and_saver():
    saver = InMemorySaver()
    return build_agency_graph(saver), saver


@pytest.fixture
def pod_a_mocked(monkeypatch) -> None:  # type: ignore[type-arg]
    """Initialise Pod A runtime and mock I/O so graph-level tests stay fast."""
    import agency.pods.pod_a.runtime as rt
    from agency.circuit_breakers import InMemoryShiftBudget
    from agency.pods.pod_a.transcripts import InMemoryTranscriptStore

    prev_sb, prev_ts = rt._shift_budget, rt._transcript_store
    rt.set_shift_budget(InMemoryShiftBudget(10_000_000))
    rt.set_transcript_store(InMemoryTranscriptStore())
    # scout_candidates returning [] means no triage/debate calls are needed.
    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=[]))
    yield
    rt._shift_budget = prev_sb
    rt._transcript_store = prev_ts


@pytest.fixture
def pod_b_mocked(monkeypatch) -> None:  # type: ignore[type-arg]
    """Initialise Pod B runtime and mock I/O so graph-level tests stay fast."""
    import agency.pods.pod_b.runtime as rt
    from agency.circuit_breakers import InMemoryShiftBudget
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
    async def test_routes_to_correct_pod(self, pod: str, pod_a_mocked: None) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config(f"route-{pod}")
        # Force APPROVE so Pod C / D don't escalate; we're testing routing only.
        task = _make_task(pod, force_decision="APPROVE")
        state = await graph.ainvoke({"task": task}, cfg)
        assert state["pod_output"].pod == pod


class TestApprovePath:
    @pytest.mark.asyncio
    async def test_approve_completes_without_error(self, pod_a_mocked: None) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("approve-1")
        task = _make_task("A")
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
    async def test_escalate_interrupts_before_human_gate(self) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("escalate-1")
        # Pod D always escalates (unless force_decision overrides it)
        task = _make_task("D")
        await graph.ainvoke({"task": task}, cfg)
        snap = await graph.aget_state(cfg)
        assert snap.next == ("human_gate",)

    @pytest.mark.asyncio
    async def test_resume_with_approve_completes(self) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("resume-approve")
        task = _make_task("D")
        await graph.ainvoke({"task": task}, cfg)
        # Inject human decision and resume
        await graph.aupdate_state(cfg, {"human_decision": "APPROVE"})
        state = await graph.ainvoke(None, cfg)
        assert state.get("error") is None
        snap = await graph.aget_state(cfg)
        assert snap.next == ()

    @pytest.mark.asyncio
    async def test_resume_with_reject_sets_error(self) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("resume-reject")
        task = _make_task("D")
        await graph.ainvoke({"task": task}, cfg)
        await graph.aupdate_state(cfg, {"human_decision": "REJECT"})
        state = await graph.ainvoke(None, cfg)
        assert state.get("error") == "rejected_by_supervisor"


class TestRecursionLimit:
    @pytest.mark.asyncio
    async def test_low_limit_raises_graph_recursion_error(self, pod_a_mocked: None) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = {"configurable": {"thread_id": "recursion-low"}, "recursion_limit": 1}
        task = _make_task("A")
        with pytest.raises(GraphRecursionError):
            await graph.ainvoke({"task": task}, cfg)

    @pytest.mark.asyncio
    async def test_default_config_succeeds(self, pod_a_mocked: None) -> None:
        saver = InMemorySaver()
        graph = build_agency_graph(saver)
        cfg = default_invoke_config("recursion-ok")
        task = _make_task("A")
        state = await graph.ainvoke({"task": task}, cfg)
        assert state.get("error") is None
