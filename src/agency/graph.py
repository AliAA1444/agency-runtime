"""Build the agency LangGraph state machine.

The Layer-3 circuit breaker (recursion_limit=GRAPH_RECURSION_LIMIT) is enforced
at invoke time via default_invoke_config(), not at compile time — StateGraph.compile()
does not accept that parameter. All callers must use default_invoke_config().
"""
from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agency.config import GRAPH_RECURSION_LIMIT
from agency.pods.pod_a.main import pod_a_node
from agency.pods.pod_b.main import pod_b_node
from agency.router import (
    route_after_human,
    route_after_supervisor,
    route_to_pod,
    router_node,
)
from agency.state import AgencyState
from agency.stubs import (
    execute_action_node,
    human_gate_node,
    log_rejection_node,
    pod_c_node,
    pod_d_node,
    supervisor_node,
)


def build_agency_graph(
    checkpointer: BaseCheckpointSaver,  # type: ignore[type-arg]
) -> CompiledStateGraph:  # type: ignore[type-arg]
    g: StateGraph = StateGraph(AgencyState)  # type: ignore[type-arg]

    g.add_node("router", router_node)
    g.add_node("pod_a", pod_a_node)
    g.add_node("pod_b", pod_b_node)
    g.add_node("pod_c", pod_c_node)
    g.add_node("pod_d", pod_d_node)
    g.add_node("supervisor", supervisor_node)
    g.add_node("execute_action", execute_action_node)
    g.add_node("human_gate", human_gate_node)
    g.add_node("log_rejection", log_rejection_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        route_to_pod,
        {"pod_a": "pod_a", "pod_b": "pod_b", "pod_c": "pod_c", "pod_d": "pod_d"},
    )
    for pod in ("pod_a", "pod_b", "pod_c", "pod_d"):
        g.add_edge(pod, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "execute_action": "execute_action",
            "log_rejection": "log_rejection",
            "human_gate": "human_gate",
        },
    )
    g.add_conditional_edges(
        "human_gate",
        route_after_human,
        {"execute_action": "execute_action", "log_rejection": "log_rejection"},
    )
    g.add_edge("execute_action", END)
    g.add_edge("log_rejection", END)

    return g.compile(checkpointer=checkpointer, interrupt_before=["human_gate"])


def default_invoke_config(thread_id: str) -> dict[str, object]:
    """Return an invoke config that enforces the Layer-3 recursion_limit circuit breaker."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }
