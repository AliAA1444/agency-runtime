"""Module-level singletons for Pod A runtime dependencies.

ShiftBudget and TranscriptStore are not serializable and must not live in
AgencyState. The orchestrator (Prompt 4 / run-shift CLI) calls the setters
once at boot. Tests call them in fixtures.

Module-level globals (not ContextVar) so that values are visible across asyncio
task boundaries — ContextVar copies don't propagate into sub-tasks spawned by
LangGraph's internal task scheduler.
"""
from __future__ import annotations

from agency.circuit_breakers import ShiftBudget
from agency.pods.cross_pod import TaskQueue
from agency.pods.pod_a.cache import ScoutCache
from agency.pods.pod_a.transcripts import TranscriptStore

_shift_budget: ShiftBudget | None = None
_transcript_store: TranscriptStore | None = None
_task_queue: TaskQueue | None = None
_scout_cache: ScoutCache | None = None


def set_shift_budget(budget: ShiftBudget) -> None:
    global _shift_budget
    _shift_budget = budget


def get_shift_budget() -> ShiftBudget:
    if _shift_budget is None:
        raise RuntimeError(
            "Pod A shift_budget not initialised — call set_shift_budget() at startup"
        )
    return _shift_budget


def set_transcript_store(store: TranscriptStore) -> None:
    global _transcript_store
    _transcript_store = store


def get_transcript_store() -> TranscriptStore:
    if _transcript_store is None:
        raise RuntimeError(
            "Pod A transcript_store not initialised — call set_transcript_store() at startup"
        )
    return _transcript_store


def set_task_queue(queue: TaskQueue) -> None:
    global _task_queue
    _task_queue = queue


def get_task_queue() -> TaskQueue | None:
    return _task_queue


def set_scout_cache(cache: ScoutCache) -> None:
    global _scout_cache
    _scout_cache = cache


def get_scout_cache() -> ScoutCache | None:
    return _scout_cache
