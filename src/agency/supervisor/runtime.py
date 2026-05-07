"""Module-level singletons for Supervisor runtime dependencies.

Same pattern as pods/pod_b/runtime.py — module globals rather than
ContextVar so values propagate across asyncio task boundaries inside
LangGraph nodes.
"""
from __future__ import annotations

from agency.circuit_breakers import ShiftBudget

_shift_budget: ShiftBudget | None = None


def set_shift_budget(budget: ShiftBudget) -> None:
    global _shift_budget
    _shift_budget = budget


def get_shift_budget() -> ShiftBudget:
    if _shift_budget is None:
        raise RuntimeError(
            "Supervisor shift_budget not initialised — call set_shift_budget() at startup"
        )
    return _shift_budget
