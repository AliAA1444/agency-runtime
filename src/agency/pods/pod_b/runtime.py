"""Module-level singletons for Pod B runtime dependencies.

Same pattern as pod_a/runtime.py — module globals rather than ContextVar so
values propagate across asyncio task boundaries inside LangGraph.
"""
from __future__ import annotations

from agency.circuit_breakers import ShiftBudget
from agency.pods.pod_b.transcripts import TranscriptStore

_shift_budget: ShiftBudget | None = None
_transcript_store: TranscriptStore | None = None


def set_shift_budget(budget: ShiftBudget) -> None:
    global _shift_budget
    _shift_budget = budget


def get_shift_budget() -> ShiftBudget:
    if _shift_budget is None:
        raise RuntimeError(
            "Pod B shift_budget not initialised — call set_shift_budget() at startup"
        )
    return _shift_budget


def set_transcript_store(store: TranscriptStore) -> None:
    global _transcript_store
    _transcript_store = store


def get_transcript_store() -> TranscriptStore:
    if _transcript_store is None:
        raise RuntimeError(
            "Pod B transcript_store not initialised — call set_transcript_store() at startup"
        )
    return _transcript_store
