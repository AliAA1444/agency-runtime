"""Supervisor package.

Public surface:
  supervisor_node          — LangGraph node: evaluates pod output, emits verdict
  human_gate_node          — LangGraph node: persists approval request + interrupt()
  execute_action           — LangGraph node: applies irreversible actions post-approval
  resume_with_human_decision — external API for resuming a paused workflow
  set_shift_budget         — call at startup to wire the shift-budget singleton
"""
from agency.supervisor.execute import execute_action
from agency.supervisor.human_gate import human_gate_node
from agency.supervisor.node import supervisor_node
from agency.supervisor.resume import resume_with_human_decision
from agency.supervisor.runtime import set_shift_budget

__all__ = [
    "execute_action",
    "human_gate_node",
    "resume_with_human_decision",
    "set_shift_budget",
    "supervisor_node",
]
