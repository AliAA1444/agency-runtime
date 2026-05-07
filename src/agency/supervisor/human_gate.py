"""Durable human-in-the-loop pause node using LangGraph's dynamic interrupt().

When the Supervisor ESCALATEs, the graph routes here. This node:
  1. Writes a pending_approvals row to Postgres (for the notification daemon).
  2. Calls interrupt({context}) — this suspends the graph, checkpointing
     all state to Postgres. Execution resumes when a human calls
     resume_with_human_decision(..., "approved"|"rejected", graph).
  3. Validates the resumed value and returns {"human_decision": value}.

The interrupt payload contains enough context for the human to decide
WITHOUT re-reading the full debate transcript. A transcript link is
included for completeness.
"""
from __future__ import annotations

import logging
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from agency.db import persist_pending_approval
from agency.state import AgencyState, HumanDecision

log = logging.getLogger(__name__)

_VALID_HUMAN_DECISIONS: frozenset[str] = frozenset({"approved", "rejected"})


def _summarize_artifact(artifact: dict[str, Any], artifact_type: str) -> str:
    """Return a ≤400-char plain-text summary of the artifact for the human gate."""
    if artifact_type == "patch_set":
        patches = artifact.get("patches", [])
        count = len(patches)
        if patches:
            first = patches[0]
            target = first.get("target_file", "?")
            vuln = first.get("vulnerability_class", "?")
            desc = str(first.get("patch_description", ""))[:200]
            return f"{count} patch(es). First: {target} ({vuln}): {desc}"[:400]
        return f"{count} patches (empty)"

    if artifact_type in ("report", "stub_A"):
        candidates = artifact.get("top_candidates", artifact.get("candidates", []))
        count = len(candidates) if isinstance(candidates, list) else 0
        raw = candidates[:3] if isinstance(candidates, list) else []
        names = [str(c.get("full_name", c)) if isinstance(c, dict) else str(c) for c in raw]
        label = ", ".join(names) if names else "none"
        return f"{count} candidate(s): {label}"[:400]

    return str(artifact)[:400]


async def human_gate_node(
    state: AgencyState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    pod_output = state.get("pod_output")
    if pod_output is None:
        raise ValueError("human_gate_node invoked without pod_output in state")

    verdict_model = state.get("pending_supervisor_verdict")
    if verdict_model is None:
        raise ValueError("human_gate_node invoked without pending_supervisor_verdict")

    thread_id: str = (config or {}).get("configurable", {}).get("thread_id", "unknown")

    artifact_summary = _summarize_artifact(pod_output.artifact, pod_output.artifact_type)
    transcript_link = f"/transcripts/{pod_output.debate_transcript_id}"

    await persist_pending_approval(
        thread_id=thread_id,
        pod=pod_output.pod,
        task_id=pod_output.task_id,
        supervisor_reasoning=verdict_model.reasoning,
        flagged_concerns=list(verdict_model.flagged_concerns),
        artifact_summary=artifact_summary,
        transcript_link=transcript_link,
    )

    human_decision: Any = interrupt(
        {
            "type": "approval_required",
            "pod": pod_output.pod,
            "task_id": pod_output.task_id,
            "summary": artifact_summary,
            "supervisor_reasoning": verdict_model.reasoning,
            "concerns": list(verdict_model.flagged_concerns),
            "transcript_link": transcript_link,
        }
    )

    if human_decision not in _VALID_HUMAN_DECISIONS:
        raise ValueError(
            f"Invalid human decision: {human_decision!r}. "
            f"Expected one of {sorted(_VALID_HUMAN_DECISIONS)}"
        )

    return {"human_decision": cast(HumanDecision, human_decision)}
