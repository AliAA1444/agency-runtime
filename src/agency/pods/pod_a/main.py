"""Pod A node — replaces the stub in agency.stubs.

Orchestrates: scout → triage → debate (top-N survivors) → transcript persist.

Graceful degradation contract: this function NEVER raises. Any BudgetExceeded
or TaskTimedOut is caught and recorded in the artifact as `truncated=True`.
The returned PodOutput always has `irreversible_action_proposed=False` because
Pod A only reads and reports — it never writes to external systems.
"""
from __future__ import annotations

import logging
from typing import Any, cast

from agency.circuit_breakers import TokenBudget, task_timeout
from agency.config import POD_TIMEOUT_SECONDS, Settings
from agency.exceptions import BudgetExceeded, TaskTimedOut
from agency.llm import TokenCountedLLM
from agency.pods.cross_pod import emit_follow_up
from agency.pods.pod_a.debate import run_debate
from agency.pods.pod_a.runtime import (
    get_scout_cache,
    get_shift_budget,
    get_task_queue,
    get_transcript_store,
)
from agency.pods.pod_a.scout import scout_candidates
from agency.pods.pod_a.transcripts import save_transcript
from agency.pods.pod_a.triage import composite_score, triage_candidate
from agency.state import (
    AgencyState,
    CandidateRepo,
    DebateOutcome,
    FocusArea,
    PodOutput,
    QualityReport,
    TriageVerdict,
)
from agency.util import bounded_gather

log = logging.getLogger(__name__)

# Indirection constant lets tests monkeypatch a single module-level name.
_POD_A_TIMEOUT = POD_TIMEOUT_SECONDS["A"]

SCOUT_LIMIT = 50
TRIAGE_CONCURRENCY = 5
DEBATE_TOP_N = 5

# Heuristic headroom check before each debate: ~4 LLM calls × ~20K worst-case each.
DEBATE_RESERVE_TOKENS = 80_000

_VALID_FOCUS_AREAS = frozenset({"developer-tools", "data-infra", "ml-tooling"})


def _build_artifact(debates: list[DebateOutcome], note: str | None) -> dict[str, object]:
    return {
        "top_candidates": [d.candidate_full_name for d in debates],
        "debates": [d.model_dump(mode="json") for d in debates],
        "truncated": note is not None,
        "note": note,
    }


async def pod_a_node(state: AgencyState) -> dict[str, Any]:
    task = state["task"]
    raw_focus = task.payload.get("focus_area", "developer-tools")
    if not isinstance(raw_focus, str) or raw_focus not in _VALID_FOCUS_AREAS:
        log.warning("invalid focus_area %r; defaulting to developer-tools", raw_focus)
        raw_focus = "developer-tools"
    focus_area = cast(FocusArea, raw_focus)

    task_budget = TokenBudget(task.daily_token_budget)
    shift_budget = get_shift_budget()
    transcript_store = get_transcript_store()
    llm_workhorse = TokenCountedLLM("workhorse", task_budget, shift_budget)
    llm_director = TokenCountedLLM("director", task_budget, shift_budget)

    debates: list[DebateOutcome] = []
    truncation_note: str | None = None

    try:
        async with task_timeout(_POD_A_TIMEOUT):
            candidates = await scout_candidates(focus_area, limit=SCOUT_LIMIT)
            log.info("Pod A scouted %d candidates for focus_area=%s", len(candidates), focus_area)

            triage_coros = [triage_candidate(c, llm_workhorse) for c in candidates]
            triage_results = await bounded_gather(
                triage_coros, max_concurrent=TRIAGE_CONCURRENCY, return_exceptions=True
            )

            survivors: list[tuple[CandidateRepo, TriageVerdict]] = []
            for cand, t in zip(candidates, triage_results, strict=True):
                if isinstance(t, BaseException):
                    log.warning("triage failed for %s: %s", cand.full_name, t)
                    continue
                if t.kill_reason is None:
                    survivors.append((cand, t))

            log.info(
                "Pod A triage: %d/%d candidates survived", len(survivors), len(candidates)
            )

            top = sorted(survivors, key=lambda ct: composite_score(ct[1]), reverse=True)[:DEBATE_TOP_N]
            for candidate, triage in top:
                if not task_budget.can_spend(DEBATE_RESERVE_TOKENS):
                    truncation_note = "task budget exhausted before all debates ran"
                    log.warning(truncation_note)
                    break
                debate = await run_debate(
                    candidate, triage, llm_workhorse, llm_director, task_id=task.task_id
                )
                debates.append(debate)
                log.info(
                    "debate complete for %s: converged=%s deferred=%s tokens=%d",
                    candidate.full_name,
                    debate.converged,
                    debate.deferred,
                    debate.tokens_consumed,
                )
    except (BudgetExceeded, TaskTimedOut) as e:
        truncation_note = f"{type(e).__name__}: {e}"
        log.warning("Pod A truncated: %s", truncation_note)

    transcript_id = await save_transcript(task.task_id, debates, transcript_store)
    artifact = _build_artifact(debates, truncation_note)

    # Cross-pod handoff: if any QualityReport carries a follow_up_suggestion,
    # enqueue it as a follow-up task for the orchestrator to pick up later.
    task_queue = get_task_queue()
    if task_queue is not None:
        for debate in debates:
            if isinstance(debate.artifact, QualityReport) and debate.artifact.follow_up_suggestion:
                suggestion = debate.artifact.follow_up_suggestion
                target = suggestion.get("target_pod", "B")
                payload = suggestion.get("payload", {})
                priority = int(suggestion.get("priority", 5))
                reason = str(suggestion.get("reason", "Pod A Director suggestion"))
                try:
                    await emit_follow_up(
                        origin_task_id=task.task_id,
                        origin_pod="A",
                        target_pod=target,
                        payload=payload if isinstance(payload, dict) else {},
                        priority=priority,
                        reason=reason,
                        queue=task_queue,
                    )
                except Exception as e:
                    log.warning("failed to emit follow-up for %s: %s", debate.candidate_full_name, e)

    scout_cache = get_scout_cache()
    if scout_cache is not None:
        try:
            cap = Settings().scout_cache_postgres_cap
            evicted = await scout_cache.evict_oldest_if_over_cap(cap)
            if evicted:
                log.info("scout cache evicted %d stale entries (cap=%d)", evicted, cap)
        except Exception as e:
            log.warning("scout cache eviction failed (non-fatal): %s", e)

    return {
        "pod_output": PodOutput(
            task_id=task.task_id,
            pod="A",
            artifact_type="report",
            artifact=artifact,
            debate_transcript_id=transcript_id,
            tokens_consumed=task_budget.consumed,
            irreversible_action_proposed=False,
        ),
        "tokens_consumed": task_budget.consumed,
    }
