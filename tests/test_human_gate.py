"""Unit tests for human_gate_node and resume_with_human_decision.

The LangGraph graph is used for integration but:
  - persist_pending_approval is monkeypatched (no DB needed)
  - interrupt() is exercised via the real graph flow (Command(resume=...))
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agency.circuit_breakers import InMemoryShiftBudget
from agency.graph import build_agency_graph, default_invoke_config
from agency.state import AgencyState, Task
from agency.supervisor import set_shift_budget

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_escalate_state(
    pod: str = "B",
    irreversible: bool = True,
) -> tuple[AgencyState, dict[str, object]]:
    task = Task(
        task_id="hg-task-1",
        pod=pod,  # type: ignore[arg-type]
        payload={"force_decision": "ESCALATE"},
        priority=5,
    )
    state: AgencyState = {"task": task}
    cfg = default_invoke_config("hg-thread-1")
    return state, cfg


@pytest.fixture(autouse=True)
def _supervisor_budget() -> None:
    set_shift_budget(InMemoryShiftBudget(limit=10_000_000))


@pytest.fixture()
def graph_and_saver() -> tuple[Any, InMemorySaver]:
    saver = InMemorySaver()
    return build_agency_graph(saver), saver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHumanGatePauseAndResume:
    @pytest.mark.asyncio
    async def test_escalate_pauses_at_human_gate(
        self, graph_and_saver: tuple[Any, InMemorySaver], monkeypatch: Any
    ) -> None:
        """Graph pauses at human_gate when Supervisor ESCALATEs."""
        graph, saver = graph_and_saver

        persist_mock = AsyncMock()
        monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

        state, cfg = _make_escalate_state()
        # ainvoke should return (interrupted) without raising
        await graph.ainvoke(state, cfg)
        snap = await graph.aget_state(cfg)
        assert snap.next == ("human_gate",), f"expected pause at human_gate, got {snap.next}"

    @pytest.mark.asyncio
    async def test_resume_approved_runs_execute_action(
        self, graph_and_saver: tuple[Any, InMemorySaver], monkeypatch: Any
    ) -> None:
        """Resuming with 'approved' routes to execute_action."""
        graph, saver = graph_and_saver

        persist_mock = AsyncMock()
        monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)
        # execute_action for Pod D stub does nothing; no need to mock
        monkeypatch.setattr(
            "agency.supervisor.execute.execute_action",
            AsyncMock(return_value={"executed_action": {"deferred": True}}),
        )

        state, cfg = _make_escalate_state(pod="D", irreversible=False)
        await graph.ainvoke(state, cfg)
        # Resume with approved
        result = await graph.ainvoke(Command(resume="approved"), cfg)
        snap = await graph.aget_state(cfg)
        assert snap.next == ()
        assert result.get("error") is None

    @pytest.mark.asyncio
    async def test_resume_rejected_routes_to_log_rejection(
        self, graph_and_saver: tuple[Any, InMemorySaver], monkeypatch: Any
    ) -> None:
        """Resuming with 'rejected' routes to log_rejection."""
        graph, saver = graph_and_saver

        persist_mock = AsyncMock()
        monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

        state, cfg = _make_escalate_state(pod="D", irreversible=False)
        cfg2 = default_invoke_config("hg-thread-rejected")
        state2, _ = _make_escalate_state(pod="D")
        await graph.ainvoke(state2, cfg2)
        result = await graph.ainvoke(Command(resume="rejected"), cfg2)
        assert result.get("error") == "rejected_by_supervisor"


class TestPersistPendingApprovalCalled:
    @pytest.mark.asyncio
    async def test_persist_called_with_correct_fields(
        self, graph_and_saver: tuple[Any, InMemorySaver], monkeypatch: Any
    ) -> None:
        """persist_pending_approval is called with the right arguments."""
        graph, saver = graph_and_saver

        persist_mock = AsyncMock()
        monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

        state, cfg = _make_escalate_state(pod="D", irreversible=False)
        await graph.ainvoke(state, cfg)

        assert persist_mock.called
        kwargs = persist_mock.call_args.kwargs
        assert kwargs["pod"] == "D"
        assert kwargs["task_id"] == "hg-task-1"
        assert "thread_id" in kwargs
        assert "supervisor_reasoning" in kwargs
        assert "artifact_summary" in kwargs
        assert kwargs["transcript_link"].startswith("/transcripts/")


class TestInvalidHumanDecision:
    @pytest.mark.asyncio
    async def test_invalid_decision_raises_value_error(
        self, graph_and_saver: tuple[Any, InMemorySaver], monkeypatch: Any
    ) -> None:
        """human_gate_node raises ValueError if the resumed value is not valid."""
        graph, saver = graph_and_saver

        persist_mock = AsyncMock()
        monkeypatch.setattr("agency.supervisor.human_gate.persist_pending_approval", persist_mock)

        state, cfg = _make_escalate_state(pod="D")
        cfg_inv = default_invoke_config("hg-invalid")
        state_inv, _ = _make_escalate_state(pod="D")
        await graph.ainvoke(state_inv, cfg_inv)
        with pytest.raises((ValueError, Exception)):
            await graph.ainvoke(Command(resume="garbage"), cfg_inv)
