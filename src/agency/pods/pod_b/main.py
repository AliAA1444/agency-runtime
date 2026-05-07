"""Pod B node — Security Auditor.

Orchestrates: diff fetch → static analysis → LLM triage → patch debate.

Graceful degradation contract: this function NEVER raises. Any BudgetExceeded,
TaskTimedOut, or I/O error is caught and recorded as `truncated=True`.
Sets `irreversible_action_proposed=True` when ≥1 PatchProposal is produced,
which routes through the human gate before any action is taken.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from agency.circuit_breakers import TokenBudget, task_timeout
from agency.config import POD_TIMEOUT_SECONDS, Settings
from agency.exceptions import BudgetExceeded, TaskTimedOut
from agency.llm import TokenCountedLLM
from agency.pods.pod_b.debate import run_debate
from agency.pods.pod_b.diff_fetcher import fetch_recent_diffs
from agency.pods.pod_b.runtime import get_shift_budget, get_transcript_store
from agency.pods.pod_b.static_analysis import run_static_analyzers
from agency.pods.pod_b.transcripts import save_transcript
from agency.pods.pod_b.triage import triage_findings
from agency.state import (
    AgencyState,
    ChangedFile,
    DebateOutcome,
    PatchProposal,
    PodOutput,
    TriagedFinding,
)

log = logging.getLogger(__name__)

_POD_B_TIMEOUT = POD_TIMEOUT_SECONDS["B"]

# Heuristic headroom: ~4 LLM calls × ~20K worst-case each
DEBATE_RESERVE_TOKENS = 80_000
DIFF_LOOKBACK_HOURS = 24


def _build_artifact(
    patches: list[PatchProposal],
    debates: list[DebateOutcome],
    note: str | None,
) -> dict[str, object]:
    return {
        "patches": [p.model_dump(mode="json") for p in patches],
        "patch_count": len(patches),
        "debates_run": len(debates),
        "truncated": note is not None,
        "note": note,
    }


async def pod_b_node(state: AgencyState) -> dict[str, Any]:
    task = state["task"]
    raw_repo = task.payload.get("target_repo", "")
    if not isinstance(raw_repo, str) or "/" not in raw_repo:
        log.warning("invalid target_repo %r; Pod B cannot proceed", raw_repo)
        return await _empty_output(task, "invalid or missing target_repo in payload")

    repo = raw_repo
    since = datetime.now(UTC) - timedelta(hours=DIFF_LOOKBACK_HOURS)
    settings = Settings()

    task_budget = TokenBudget(task.daily_token_budget)
    shift_budget = get_shift_budget()
    transcript_store = get_transcript_store()
    llm_workhorse = TokenCountedLLM("workhorse", task_budget, shift_budget)
    llm_director = TokenCountedLLM("director", task_budget, shift_budget)

    debates: list[DebateOutcome] = []
    patches: list[PatchProposal] = []
    truncation_note: str | None = None

    try:
        async with task_timeout(_POD_B_TIMEOUT):
            changed_files: list[ChangedFile] = await fetch_recent_diffs(
                repo, since, settings.github_token
            )
            log.info("Pod B fetched %d changed files from %s", len(changed_files), repo)

            findings = await run_static_analyzers(changed_files)
            log.info("Pod B: %d raw findings from static analysis", len(findings))

            triaged: list[TriagedFinding] = await triage_findings(findings, llm_workhorse)
            log.info("Pod B: %d actionable findings after triage", len(triaged))

            for tf in triaged:
                if not task_budget.can_spend(DEBATE_RESERVE_TOKENS):
                    truncation_note = "task budget exhausted before all patch debates ran"
                    log.warning(truncation_note)
                    break
                file = next(
                    (f for f in changed_files if f.path == tf.finding.file_path),
                    None,
                )
                if file is None:
                    log.warning("no ChangedFile for %s — skipping debate", tf.finding.file_path)
                    continue
                outcome = await run_debate(
                    tf, file, llm_workhorse, llm_director, task_id=task.task_id
                )
                debates.append(outcome)
                if isinstance(outcome.artifact, PatchProposal):
                    patches.append(outcome.artifact)
                log.info(
                    "debate complete for %s: converged=%s deferred=%s tokens=%d",
                    tf.finding.file_path,
                    outcome.converged,
                    outcome.deferred,
                    outcome.tokens_consumed,
                )

    except (BudgetExceeded, TaskTimedOut, httpx.HTTPError, OSError) as e:
        truncation_note = f"{type(e).__name__}: {e}"
        log.warning("Pod B truncated: %s", truncation_note)

    transcript_id = await save_transcript(task.task_id, debates, transcript_store)
    artifact = _build_artifact(patches, debates, truncation_note)

    return {
        "pod_output": PodOutput(
            task_id=task.task_id,
            pod="B",
            artifact_type="patch_set",
            artifact=artifact,
            debate_transcript_id=transcript_id,
            tokens_consumed=task_budget.consumed,
            irreversible_action_proposed=bool(patches),
        ),
        "tokens_consumed": task_budget.consumed,
    }


async def _empty_output(task: Any, note: str) -> dict[str, Any]:
    from uuid import uuid4

    return {
        "pod_output": PodOutput(
            task_id=task.task_id,
            pod="B",
            artifact_type="patch_set",
            artifact={
                "patches": [],
                "patch_count": 0,
                "debates_run": 0,
                "truncated": True,
                "note": note,
            },
            debate_transcript_id=str(uuid4()),
            tokens_consumed=0,
            irreversible_action_proposed=False,
        ),
        "tokens_consumed": 0,
    }
