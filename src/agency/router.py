"""Routing functions for the LangGraph agency graph."""
from __future__ import annotations

from agency.state import AgencyState


async def router_node(state: AgencyState) -> dict[str, object]:
    """Passthrough node; exists to give the first conditional edge a stable source."""
    return {}


def route_to_pod(state: AgencyState) -> str:
    return f"pod_{state['task'].pod.lower()}"


def route_after_supervisor(state: AgencyState) -> str:
    verdict = state["pending_supervisor_verdict"]
    assert verdict is not None, "route_after_supervisor requires a supervisor verdict"
    if verdict.decision == "APPROVE":
        return "execute_action"
    if verdict.decision == "REJECT":
        return "log_rejection"
    return "human_gate"


def route_after_human(state: AgencyState) -> str:
    return "execute_action" if state.get("human_decision") == "approved" else "log_rejection"
