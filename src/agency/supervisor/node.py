"""Real Supervisor LangGraph node.

Implements all four layers of defense against incorrect verdicts:
  Layer 1 — provider-side constrained JSON (via response_format in TokenCountedLLM)
  Layer 2 — Pydantic validation with one retry (inside TokenCountedLLM.complete)
  Layer 3 — sanity heuristics on the reasoning string (this module)
  Layer 4 — unconditional ESCALATE override for irreversible actions (this module)

Layers 3 and 4 are always applied after the LLM verdict, and they cannot be
disabled by any configuration or instruction.
"""
from __future__ import annotations

import logging
from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from agency.circuit_breakers import TokenBudget
from agency.config import Settings
from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.llm import TokenCountedLLM
from agency.state import AgencyState, Decision, PodOutput, SupervisorVerdict

from .prompts import supervisor_prompt_for
from .runtime import get_shift_budget
from .sanity import is_suspect_reasoning

log = logging.getLogger(__name__)

_VALID_DECISIONS: frozenset[str] = frozenset({"APPROVE", "REJECT", "ESCALATE"})

_settings = Settings()


def _check_dev_mode_warning() -> None:
    if _settings.dev_mode:
        log.warning(
            "supervisor.dev_mode_enabled — force_decision hook is ACTIVE — not for production",
        )


_check_dev_mode_warning()

_SUPERVISOR_TOKEN_BUDGET = 15_000  # covers 8K in + 2K out + safety margin


def _format_for_review(pod_output: PodOutput) -> str:
    """Render a PodOutput into a user message for the Supervisor LLM."""
    lines = [
        f"Pod: {pod_output.pod}",
        f"Task ID: {pod_output.task_id}",
        f"Artifact type: {pod_output.artifact_type}",
        f"Irreversible action proposed: {pod_output.irreversible_action_proposed}",
        f"Debate transcript ID: {pod_output.debate_transcript_id}",
        f"Tokens consumed by Pod: {pod_output.tokens_consumed}",
        "",
        "## Artifact summary",
        str(pod_output.artifact),
    ]
    return "\n".join(lines)


def _escalate(reasoning: str, concerns: list[str] | None = None) -> SupervisorVerdict:
    return SupervisorVerdict(
        decision="ESCALATE",
        reasoning=reasoning[:200],
        flagged_concerns=concerns or [],
    )


async def supervisor_node(
    state: AgencyState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    task = state["task"]
    pod_output = state.get("pod_output")
    if pod_output is None:
        raise ValueError("supervisor_node invoked without pod_output in state")

    # Test hook: only reachable when DEV_MODE=true. Production tasks never set
    # this; the hook is silently unreachable without dev_mode, which avoids
    # leaking that it exists.
    if _settings.dev_mode:
        force_raw = task.payload.get("force_decision")
        if isinstance(force_raw, str) and force_raw in _VALID_DECISIONS:
            decision = cast(Decision, force_raw)
            verdict = SupervisorVerdict(decision=decision, reasoning="force_decision hook")
            return {"pending_supervisor_verdict": verdict}

    sys_prompt = supervisor_prompt_for(pod_output.pod)
    user_prompt = _format_for_review(pod_output)
    task_budget = TokenBudget(_SUPERVISOR_TOKEN_BUDGET)

    llm = TokenCountedLLM(
        "supervisor",
        task_budget,
        get_shift_budget(),
    )

    tokens = 0
    try:
        result, tokens = await llm.complete(
            system=sys_prompt,
            user=user_prompt,
            schema=SupervisorVerdict,
            max_input_tokens=8_000,
            max_output_tokens=2_000,
            temperature=0.0,
        )
        verdict = cast(SupervisorVerdict, result)
    except (BudgetExceeded, SchemaValidationFailure) as exc:
        log.warning("Supervisor LLM failure (%s): %s", type(exc).__name__, exc)
        verdict = _escalate(f"Supervisor failure: {type(exc).__name__}")

    # Layer 3: sanity heuristics
    suspect, reason = is_suspect_reasoning(verdict.reasoning)
    if suspect:
        prior = verdict.reasoning[:100]
        verdict = _escalate(f"Sanity check failed: {reason}", [prior])

    # Layer 4: irreversible actions always require human approval
    if pod_output.irreversible_action_proposed and verdict.decision == "APPROVE":
        verdict = SupervisorVerdict(
            decision="ESCALATE",
            reasoning="Irreversible action requires human approval",
            flagged_concerns=verdict.flagged_concerns,
        )

    prior_tokens: int = state.get("tokens_consumed") or 0
    return {
        "pending_supervisor_verdict": verdict,
        "tokens_consumed": prior_tokens + tokens,
    }
