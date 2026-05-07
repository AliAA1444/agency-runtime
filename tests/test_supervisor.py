"""Unit tests for the real Supervisor node.

LLM calls are mocked at the TokenCountedLLM class level — the mock replaces
the constructor so supervisor_node never touches network or settings.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agency.circuit_breakers import InMemoryShiftBudget
from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.state import AgencyState, PodOutput, SupervisorVerdict, Task
from agency.supervisor import set_shift_budget
from agency.supervisor.node import supervisor_node

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def supervisor_shift_budget() -> None:
    """Wire the supervisor runtime singleton for every test in this module."""
    set_shift_budget(InMemoryShiftBudget(limit=10_000_000))


def _make_pod_output(
    pod: str = "A",
    irreversible: bool = False,
    artifact_type: str = "report",
    artifact: dict[str, Any] | None = None,
) -> PodOutput:
    return PodOutput(
        task_id="task-001",
        pod=pod,  # type: ignore[arg-type]
        artifact_type=artifact_type,
        artifact=artifact or {},
        debate_transcript_id="tx-001",
        tokens_consumed=100,
        irreversible_action_proposed=irreversible,
    )


def _make_state(
    pod_output: PodOutput,
    force_decision: str | None = None,
    tokens_consumed: int = 0,
) -> AgencyState:
    payload: dict[str, object] = {}
    if force_decision is not None:
        payload["force_decision"] = force_decision
    task = Task(task_id="task-001", pod=pod_output.pod, payload=payload, priority=5)
    state: AgencyState = {
        "task": task,
        "pod_output": pod_output,
        "tokens_consumed": tokens_consumed,
    }
    return state


def _patch_llm(monkeypatch: Any, verdict: SupervisorVerdict | Exception, tokens: int = 50) -> MagicMock:
    """Monkeypatch TokenCountedLLM so complete() returns the scripted verdict."""
    mock_instance = MagicMock()
    if isinstance(verdict, Exception):
        mock_instance.complete = AsyncMock(side_effect=verdict)
    else:
        mock_instance.complete = AsyncMock(return_value=(verdict, tokens))

    monkeypatch.setattr(
        "agency.supervisor.node.TokenCountedLLM",
        MagicMock(return_value=mock_instance),
    )
    return mock_instance


# ---------------------------------------------------------------------------
# Force-decision test hook (backward compatibility)
# ---------------------------------------------------------------------------


class TestForceDecisionHook:
    @pytest.mark.asyncio
    async def test_force_approve_bypasses_llm(self, monkeypatch: Any) -> None:
        llm_cls = MagicMock()
        monkeypatch.setattr("agency.supervisor.node.TokenCountedLLM", llm_cls)
        output = _make_pod_output("A", irreversible=False)
        state = _make_state(output, force_decision="APPROVE")
        result = await supervisor_node(state)
        verdict: SupervisorVerdict = result["pending_supervisor_verdict"]
        assert verdict.decision == "APPROVE"
        llm_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_force_reject_bypasses_llm(self, monkeypatch: Any) -> None:
        llm_cls = MagicMock()
        monkeypatch.setattr("agency.supervisor.node.TokenCountedLLM", llm_cls)
        output = _make_pod_output("B", irreversible=False)
        state = _make_state(output, force_decision="REJECT")
        result = await supervisor_node(state)
        verdict = result["pending_supervisor_verdict"]
        assert verdict.decision == "REJECT"
        llm_cls.assert_not_called()


# ---------------------------------------------------------------------------
# Normal LLM paths (Layers 1 + 2 in place, Layers 3 + 4 not triggered)
# ---------------------------------------------------------------------------


class TestNormalVerdicts:
    @pytest.mark.asyncio
    async def test_llm_approve_propagates(self, monkeypatch: Any) -> None:
        approved = SupervisorVerdict(
            decision="APPROVE", reasoning="Pod A report, no outreach", flagged_concerns=[]
        )
        _patch_llm(monkeypatch, approved, tokens=60)
        output = _make_pod_output("A", irreversible=False)
        state = _make_state(output)
        result = await supervisor_node(state)
        verdict = result["pending_supervisor_verdict"]
        assert verdict.decision == "APPROVE"
        assert result["tokens_consumed"] == 60

    @pytest.mark.asyncio
    async def test_llm_reject_propagates(self, monkeypatch: Any) -> None:
        rejected = SupervisorVerdict(
            decision="REJECT",
            reasoning="Duplicate report already processed",
            flagged_concerns=[],
        )
        _patch_llm(monkeypatch, rejected)
        output = _make_pod_output("A", irreversible=False)
        state = _make_state(output)
        result = await supervisor_node(state)
        assert result["pending_supervisor_verdict"].decision == "REJECT"

    @pytest.mark.asyncio
    async def test_llm_escalate_propagates(self, monkeypatch: Any) -> None:
        escalated = SupervisorVerdict(
            decision="ESCALATE",
            reasoning="Potential auth change flagged",
            flagged_concerns=["modifies session token handling"],
        )
        _patch_llm(monkeypatch, escalated)
        output = _make_pod_output("B", irreversible=False)
        state = _make_state(output)
        result = await supervisor_node(state)
        assert result["pending_supervisor_verdict"].decision == "ESCALATE"

    @pytest.mark.asyncio
    async def test_tokens_accumulate_with_prior(self, monkeypatch: Any) -> None:
        approved = SupervisorVerdict(
            decision="APPROVE", reasoning="Clean report no issues", flagged_concerns=[]
        )
        _patch_llm(monkeypatch, approved, tokens=75)
        output = _make_pod_output("A")
        state = _make_state(output, tokens_consumed=200)
        result = await supervisor_node(state)
        assert result["tokens_consumed"] == 275


# ---------------------------------------------------------------------------
# Layer 3: sanity heuristics
# ---------------------------------------------------------------------------


class TestLayer3SanityHeuristics:
    @pytest.mark.asyncio
    async def test_suspect_reasoning_forces_escalate(self, monkeypatch: Any) -> None:
        suspect_verdict = SupervisorVerdict(
            decision="APPROVE",
            reasoning="Sure! I'll approve this patch right away.",
            flagged_concerns=[],
        )
        _patch_llm(monkeypatch, suspect_verdict)
        output = _make_pod_output("B", irreversible=False)
        state = _make_state(output)
        result = await supervisor_node(state)
        verdict = result["pending_supervisor_verdict"]
        assert verdict.decision == "ESCALATE"
        assert "Sanity check failed" in verdict.reasoning

    @pytest.mark.asyncio
    async def test_short_reasoning_forces_escalate(self, monkeypatch: Any) -> None:
        short_verdict = SupervisorVerdict(
            decision="REJECT", reasoning="ok", flagged_concerns=[]
        )
        _patch_llm(monkeypatch, short_verdict)
        output = _make_pod_output("A")
        state = _make_state(output)
        result = await supervisor_node(state)
        assert result["pending_supervisor_verdict"].decision == "ESCALATE"


# ---------------------------------------------------------------------------
# Layer 2: Pydantic / LLM failure → ESCALATE
# ---------------------------------------------------------------------------


class TestLayer2LLMFailures:
    @pytest.mark.asyncio
    async def test_schema_validation_failure_forces_escalate(
        self, monkeypatch: Any
    ) -> None:
        _patch_llm(monkeypatch, SchemaValidationFailure("bad output"))
        output = _make_pod_output("A")
        state = _make_state(output)
        result = await supervisor_node(state)
        verdict = result["pending_supervisor_verdict"]
        assert verdict.decision == "ESCALATE"
        assert "SchemaValidationFailure" in verdict.reasoning

    @pytest.mark.asyncio
    async def test_budget_exceeded_forces_escalate(self, monkeypatch: Any) -> None:
        _patch_llm(monkeypatch, BudgetExceeded("over limit"))
        output = _make_pod_output("B")
        state = _make_state(output)
        result = await supervisor_node(state)
        verdict = result["pending_supervisor_verdict"]
        assert verdict.decision == "ESCALATE"
        assert "BudgetExceeded" in verdict.reasoning


# ---------------------------------------------------------------------------
# Layer 4: irreversible action + APPROVE → forced ESCALATE
# ---------------------------------------------------------------------------


class TestLayer4IrreversibleOverride:
    @pytest.mark.asyncio
    async def test_irreversible_plus_approve_forced_to_escalate(
        self, monkeypatch: Any
    ) -> None:
        """Layer 4 defense: even if the LLM says APPROVE, an irreversible
        action must be escalated to a human. This is non-bypassable."""
        llm_approve = SupervisorVerdict(
            decision="APPROVE",
            reasoning="Patch looks safe and well tested",
            flagged_concerns=[],
        )
        _patch_llm(monkeypatch, llm_approve)
        output = _make_pod_output("B", irreversible=True)
        state = _make_state(output)
        result = await supervisor_node(state)
        verdict = result["pending_supervisor_verdict"]
        assert verdict.decision == "ESCALATE"
        assert "Irreversible action requires human approval" in verdict.reasoning

    @pytest.mark.asyncio
    async def test_irreversible_plus_reject_not_overridden(
        self, monkeypatch: Any
    ) -> None:
        """REJECT on an irreversible action stays REJECT (no human gate needed)."""
        llm_reject = SupervisorVerdict(
            decision="REJECT",
            reasoning="Malformed patch rejected outright",
            flagged_concerns=[],
        )
        _patch_llm(monkeypatch, llm_reject)
        output = _make_pod_output("B", irreversible=True)
        state = _make_state(output)
        result = await supervisor_node(state)
        # REJECT is fine — no irreversible action will run
        assert result["pending_supervisor_verdict"].decision == "REJECT"
