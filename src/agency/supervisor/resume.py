"""External API for resuming a paused workflow after human approval or rejection.

The human calls resume_with_human_decision("approved"|"rejected") and the
graph picks up exactly where it left off inside human_gate_node, receiving
the value passed here as the return value of interrupt().
"""
from __future__ import annotations

from typing import Any

from langgraph.types import Command

from agency.config import GRAPH_RECURSION_LIMIT
from agency.state import HumanDecision

_VALID: frozenset[str] = frozenset({"approved", "rejected"})


async def resume_with_human_decision(
    thread_id: str,
    decision: HumanDecision,
    graph: Any,
) -> dict[str, Any]:
    """Resume a paused workflow thread with a human APPROVE or REJECT decision.

    Args:
        thread_id: The LangGraph thread ID that is currently paused.
        decision:  "approved" or "rejected".
        graph:     The compiled LangGraph graph (CompiledStateGraph).

    Returns the final graph state dict.
    """
    if decision not in _VALID:
        raise ValueError(
            f"Invalid decision {decision!r}. Must be one of {sorted(_VALID)}"
        )
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }
    result: dict[str, Any] = await graph.ainvoke(Command(resume=decision), config)
    return result
