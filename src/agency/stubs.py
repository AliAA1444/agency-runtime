"""Stub nodes for the LangGraph agency graph.

Pods C and D remain as stubs pending their dedicated implementation prompts.
The Supervisor, human_gate, and execute_action nodes now live in
agency.supervisor.
"""
from __future__ import annotations

from typing import Any

from agency.state import AgencyState, PodOutput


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


async def log_rejection_node(state: AgencyState) -> dict[str, Any]:
    return {"error": "rejected_by_supervisor"}
