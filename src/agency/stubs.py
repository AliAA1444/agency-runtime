"""Stub nodes for the LangGraph agency graph.

All Pod / Supervisor / action nodes are deterministic stubs.
Real implementations (LLM calls, debate loops) arrive in Prompt 3.
"""
from __future__ import annotations

from typing import Any, cast

from agency.state import AgencyState, Decision, PodOutput, SupervisorVerdict

_VALID_DECISIONS: frozenset[str] = frozenset({"APPROVE", "REJECT", "ESCALATE"})


async def pod_a_node(state: AgencyState) -> dict[str, Any]:
    task = state["task"]
    return {
        "pod_output": PodOutput(
            task_id=task.task_id,
            pod="A",
            artifact_type="stub_A",
            artifact={},
            debate_transcript_id="stub-transcript",
            tokens_consumed=0,
            irreversible_action_proposed=False,
        ),
        "tokens_consumed": 0,
    }


async def pod_b_node(state: AgencyState) -> dict[str, Any]:
    task = state["task"]
    return {
        "pod_output": PodOutput(
            task_id=task.task_id,
            pod="B",
            artifact_type="stub_B",
            artifact={},
            debate_transcript_id="stub-transcript",
            tokens_consumed=0,
            irreversible_action_proposed=False,
        ),
        "tokens_consumed": 0,
    }


async def pod_c_node(state: AgencyState) -> dict[str, Any]:
    task = state["task"]
    return {
        "pod_output": PodOutput(
            task_id=task.task_id,
            pod="C",
            artifact_type="stub_C",
            artifact={},
            debate_transcript_id="stub-transcript",
            tokens_consumed=0,
            irreversible_action_proposed=True,
        ),
        "tokens_consumed": 0,
    }


async def pod_d_node(state: AgencyState) -> dict[str, Any]:
    task = state["task"]
    return {
        "pod_output": PodOutput(
            task_id=task.task_id,
            pod="D",
            artifact_type="stub_D",
            artifact={},
            debate_transcript_id="stub-transcript",
            tokens_consumed=0,
            irreversible_action_proposed=False,
        ),
        "tokens_consumed": 0,
    }


async def supervisor_node(state: AgencyState) -> dict[str, Any]:
    """Deterministic stub supervisor.

    Routing policy (in priority order):
      1. task.payload["force_decision"] (test hook) → returns that decision verbatim
      2. Pod C (irreversible) or Pod D → ESCALATE
      3. otherwise → APPROVE
    """
    task = state["task"]
    pod_output = state["pod_output"]
    assert pod_output is not None, "supervisor_node requires pod_output in state"

    force_raw = task.payload.get("force_decision")
    decision: Decision
    if isinstance(force_raw, str) and force_raw in _VALID_DECISIONS:
        decision = cast(Decision, force_raw)
    elif pod_output.irreversible_action_proposed or pod_output.pod == "D":
        decision = "ESCALATE"
    else:
        decision = "APPROVE"

    return {"pending_supervisor_verdict": SupervisorVerdict(decision=decision, reasoning="stub")}


async def execute_action_node(state: AgencyState) -> dict[str, Any]:
    return {"error": None}


async def human_gate_node(state: AgencyState) -> dict[str, Any]:
    # Graph interrupts BEFORE this node. On resume, human_decision is already
    # injected into state by the caller via graph.aupdate_state().
    return {}


async def log_rejection_node(state: AgencyState) -> dict[str, Any]:
    return {"error": "rejected_by_supervisor"}
