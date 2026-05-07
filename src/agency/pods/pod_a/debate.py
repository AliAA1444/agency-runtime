"""Per-candidate debate orchestration for Pod A.

Implements the protocol in `.claude/workflows/debate-protocol.md`:
  Round 1: Innovator generates 1–3 proposals; Critic attacks task context.
           Both run in parallel with no cross-visibility.
  Round 2: Innovator rebuts; Critic produces targeted attacks against the
           proposals.
  Round 3: Conditional. Only when not yet converged AND ≥1 fatal attack from
           round 2 remains unresolved.
  Director synthesis at the end produces a QualityReport or DEFER.

Convergence (per the protocol): a round converges when the Critic produces no
new severity≥medium attacks that weren't already present in the prior round.

Token-budget exhaustion (BudgetExceeded) at any point degrades gracefully: we
return whatever rounds completed, mark `deferred=True`, and let the caller
record the partial transcript.
"""
from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.llm import TokenCountedLLM
from agency.state import (
    Attack,
    AttackList,
    CandidateRepo,
    DebateOutcome,
    DebateRound,
    Proposal,
    ProposalList,
    QualityReport,
    Rebuttal,
    RebuttalList,
    TriageVerdict,
)

log = logging.getLogger(__name__)


# --- Per-LLM-call caps (Layer-1 circuit breaker; see CLAUDE.md) -----------

INNOVATOR_MAX_INPUT = 1500
INNOVATOR_MAX_OUTPUT = 600  # JSON wrapper for up to 3 proposals
CRITIC_MAX_INPUT = 1500
CRITIC_MAX_OUTPUT = 600
DIRECTOR_MAX_INPUT = 8000
DIRECTOR_MAX_OUTPUT = 2000

MAX_ROUNDS = 3


# --- System-prompt loading (cached at module init, NEVER per call) --------


def _project_root() -> Path:
    """Resolve the project root by walking up until .claude/ is found.

    Importing this module without a reachable .claude/agents/ directory is a
    configuration error, so we raise immediately rather than swallowing it.
    """
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / ".claude" / "agents").is_dir():
            return parent
    raise RuntimeError(
        f"could not locate .claude/agents/ relative to {here} — "
        "agency-runtime requires the dotclaude config to be present"
    )


def _strip_frontmatter(text: str) -> str:
    return re.sub(r"\A---\n.*?\n---\n+", "", text, count=1, flags=re.DOTALL)


def _load_prompt(name: str) -> str:
    path = _project_root() / ".claude" / "agents" / f"{name}.md"
    return _strip_frontmatter(path.read_text(encoding="utf-8")).strip()


# These three are loaded ONCE at import. Reading them per-call would be a bug.
INNOVATOR_SYSTEM = _load_prompt("innovator")
CRITIC_SYSTEM = _load_prompt("critic")
DIRECTOR_SYSTEM = _load_prompt("director")


# Output-format overrides: the .md prompts say "JSON array" but the
# OpenAI-compatible json_object response_format requires a top-level object.
# We append an explicit wrapper instruction at the end so the model wraps the
# array in {"proposals": [...]} / {"attacks": [...]} / {"rebuttals": [...]}.
_INNOVATOR_OVERRIDE = (
    "\n\n---\nOUTPUT FORMAT OVERRIDE: Ignore any earlier instruction to emit a "
    'bare JSON array. Wrap your output in a JSON object: {"proposals": [...]}. '
    "Output only that object — no prose, no markdown fences."
)
_CRITIC_OVERRIDE = (
    "\n\n---\nOUTPUT FORMAT OVERRIDE: Ignore any earlier instruction to emit a "
    'bare JSON array. Wrap your output in a JSON object: {"attacks": [...]}. '
    "An empty list is valid. Output only that object — no prose, no fences."
)
_REBUTTAL_OVERRIDE = (
    "\n\n---\nROUND 2 INSTRUCTIONS: For each Critic attack you can credibly "
    'rebut, produce a Rebuttal. Output a JSON object: {"rebuttals": [...]}. '
    "Each rebuttal must have target_proposal_id, response (≤400 chars), and "
    "concedes (boolean). Empty list is valid if you concede everything."
)
_DIRECTOR_NOTE = (
    "\n\n---\nIMPORTANT: If the debate has unresolved fatal-severity attacks "
    "after the maximum rounds, respond with exactly the literal string DEFER "
    "and nothing else. Otherwise respond with the QualityReport JSON object."
)


# --- Helpers ---------------------------------------------------------------


def _serialize_proposals(proposals: list[Proposal]) -> str:
    return ProposalList(proposals=proposals).model_dump_json(indent=2)


def _serialize_attacks(attacks: list[Attack]) -> str:
    return AttackList(attacks=attacks).model_dump_json(indent=2)


def _serialize_candidate(candidate: CandidateRepo, triage: TriageVerdict) -> str:
    return (
        f"pod_context: pod_a\n"
        f"candidate.full_name: {candidate.full_name}\n"
        f"candidate.url: {candidate.url}\n"
        f"candidate.stars: {candidate.stars}\n"
        f"candidate.last_pushed: {candidate.last_pushed.isoformat()}\n"
        f"candidate.license: {candidate.license}\n"
        f"candidate.primary_language: {candidate.primary_language}\n"
        f"candidate.contributor_concentration: {candidate.contributor_concentration:.2f}\n"
        f"candidate.description: {candidate.description}\n"
        f"triage.commercial_potential: {triage.commercial_potential}\n"
        f"triage.implementation_quality: {triage.implementation_quality}\n"
        f"triage.market_adjacency: {triage.market_adjacency}\n"
        f"triage.primary_concept: {triage.primary_concept}\n"
        f"\nREADME excerpt:\n{candidate.readme_excerpt}\n"
    )


def _drop_attacks_without_falsifiable_test(attacks: list[Attack]) -> list[Attack]:
    """Hard-enforced policy from .claude/agents/critic.md."""
    return [a for a in attacks if a.falsifiable_test.strip()]


_SEVERITY_RANK: dict[str, int] = {"low": 0, "medium": 1, "high": 2, "fatal": 3}


def _new_serious_attacks(prev: list[Attack], curr: list[Attack]) -> list[Attack]:
    """Attacks of severity≥medium in `curr` not present (by claim text) in `prev`."""
    prev_keys = {(a.target_proposal_id, a.claim.strip().lower()) for a in prev}
    out: list[Attack] = []
    for a in curr:
        if _SEVERITY_RANK.get(a.severity, 0) < 1:
            continue
        if (a.target_proposal_id, a.claim.strip().lower()) in prev_keys:
            continue
        out.append(a)
    return out


def _has_unresolved_fatal(attacks: list[Attack], rebuttals: list[Rebuttal]) -> bool:
    fatal = [a for a in attacks if a.severity == "fatal"]
    if not fatal:
        return False
    # An attack is "rebutted" only if a non-conceding rebuttal targets the
    # same proposal. We can't match attack→rebuttal more precisely without a
    # second LLM call; this approximation is conservative (favors ESCALATE).
    rebutted_proposals = {r.target_proposal_id for r in rebuttals if not r.concedes}
    return any(a.target_proposal_id not in rebutted_proposals for a in fatal)


# --- Per-round agent calls -------------------------------------------------


async def innovator_round(
    pod_context: str,
    candidate: CandidateRepo,
    triage: TriageVerdict,
    prior_proposals: list[Proposal],
    prior_attacks: list[Attack] | None,
    llm: TokenCountedLLM,
) -> tuple[list[Proposal], int]:
    """Round 1 (prior_attacks=None) or Round 2/3 (prior_attacks supplied) call."""
    user_parts = [_serialize_candidate(candidate, triage)]
    if prior_attacks is not None:
        user_parts.append(
            "\nYour Round 1 proposals:\n" + _serialize_proposals(prior_proposals)
        )
        user_parts.append("\nCritic attacks to address:\n" + _serialize_attacks(prior_attacks))
        user_parts.append(
            "\nProduce 1–3 revised or new proposals that address the attacks. "
            "Same JSON wrapper {\"proposals\": [...]}."
        )
    user = "".join(user_parts)
    output, tokens = await llm.complete(
        system=INNOVATOR_SYSTEM + _INNOVATOR_OVERRIDE,
        user=user,
        schema=ProposalList,
        max_input_tokens=INNOVATOR_MAX_INPUT,
        max_output_tokens=INNOVATOR_MAX_OUTPUT,
    )
    plist = cast(ProposalList, output)
    return plist.proposals, tokens


async def critic_round(
    candidate: CandidateRepo,
    triage: TriageVerdict,
    target_proposals: list[Proposal] | None,
    prior_attacks: list[Attack],
    llm: TokenCountedLLM,
    *,
    final_round_only_unresolved: bool = False,
) -> tuple[list[Attack], int]:
    """Round 1: target_proposals=None → attack the task approach.
    Round 2/3: target_proposals supplied → produce attacks tied to proposal_ids.
    """
    user_parts = [_serialize_candidate(candidate, triage)]
    if target_proposals is None:
        user_parts.append(
            "\nNo proposals are available yet (Round 1). "
            "Attack the task-level approach: surface risks of pursuing this "
            "candidate at all. Produce attacks even though target_proposal_id "
            "must reference a proposal — use 'task' as the target_proposal_id "
            "for task-level attacks."
        )
    else:
        user_parts.append("\nProposals to attack:\n" + _serialize_proposals(target_proposals))
        if final_round_only_unresolved:
            user_parts.append(
                "\nROUND 3: Restrict attacks to severity≥medium issues that "
                "remained unresolved after Round 2. No new attack categories.\n"
                "Prior attacks (for reference):\n" + _serialize_attacks(prior_attacks)
            )
    user = "".join(user_parts)
    output, tokens = await llm.complete(
        system=CRITIC_SYSTEM + _CRITIC_OVERRIDE,
        user=user,
        schema=AttackList,
        max_input_tokens=CRITIC_MAX_INPUT,
        max_output_tokens=CRITIC_MAX_OUTPUT,
    )
    alist = cast(AttackList, output)
    return _drop_attacks_without_falsifiable_test(alist.attacks), tokens


async def innovator_rebut(
    candidate: CandidateRepo,
    triage: TriageVerdict,
    proposals: list[Proposal],
    attacks: list[Attack],
    llm: TokenCountedLLM,
) -> tuple[list[Rebuttal], int]:
    """Innovator's rebuttals to the Critic's attacks. Distinct from a new
    proposal round so we can track them separately in the transcript.
    """
    user = (
        _serialize_candidate(candidate, triage)
        + "\nYour proposals:\n"
        + _serialize_proposals(proposals)
        + "\nCritic attacks:\n"
        + _serialize_attacks(attacks)
        + _REBUTTAL_OVERRIDE
    )
    output, tokens = await llm.complete(
        system=INNOVATOR_SYSTEM,
        user=user,
        schema=RebuttalList,
        max_input_tokens=INNOVATOR_MAX_INPUT,
        max_output_tokens=INNOVATOR_MAX_OUTPUT,
    )
    rlist = cast(RebuttalList, output)
    return rlist.rebuttals, tokens


async def director_synthesis(
    task_id: str,
    candidate: CandidateRepo,
    rounds: list[DebateRound],
    converged: bool,
    fatal_unresolved: bool,
    llm: TokenCountedLLM,
) -> tuple[QualityReport | None, int]:
    """Returns (report, tokens). report is None when the Director outputs DEFER.

    DEFER is emitted as plain text (per .claude/agents/director.md), so we
    can't use a Pydantic schema directly — we parse manually and fall back to
    DEFER on validation failure.
    """
    transcript_lines: list[str] = [
        f"task_id: {task_id}",
        "pod: A",
        f"project: {candidate.full_name}",
        f"converged: {converged}",
        f"fatal_unresolved: {fatal_unresolved}",
        f"rounds_completed: {len(rounds)}",
    ]
    for r in rounds:
        transcript_lines.append(f"\n=== Round {r.round_index} ===")
        if r.proposals:
            transcript_lines.append("Proposals:\n" + _serialize_proposals(r.proposals))
        if r.attacks:
            transcript_lines.append("Attacks:\n" + _serialize_attacks(r.attacks))
        if r.rebuttals:
            transcript_lines.append(
                "Rebuttals:\n" + RebuttalList(rebuttals=r.rebuttals).model_dump_json(indent=2)
            )
    user = "\n".join(transcript_lines)

    text_output, tokens = await llm.complete(
        system=DIRECTOR_SYSTEM + _DIRECTOR_NOTE,
        user=user,
        schema=None,
        max_input_tokens=DIRECTOR_MAX_INPUT,
        max_output_tokens=DIRECTOR_MAX_OUTPUT,
    )
    text = cast(str, text_output).strip()
    if text.upper() == "DEFER" or text.upper().startswith("DEFER"):
        return None, tokens
    try:
        return QualityReport.model_validate_json(text), tokens
    except ValidationError as e:
        log.warning(
            "Director output failed QualityReport validation; treating as DEFER: %s", e
        )
        return None, tokens


# --- Orchestration ---------------------------------------------------------


def _wrap_partial(
    candidate: CandidateRepo,
    rounds: list[DebateRound],
    tokens: int,
    note: str,
) -> DebateOutcome:
    return DebateOutcome(
        candidate_full_name=candidate.full_name,
        rounds=rounds,
        converged=False,
        fatal_unresolved=True,  # conservative — defer to humans
        artifact=None,
        deferred=True,
        tokens_consumed=tokens,
        note=note,
    )


async def run_debate(
    candidate: CandidateRepo,
    triage: TriageVerdict,
    llm_workhorse: TokenCountedLLM,
    llm_director: TokenCountedLLM,
    *,
    task_id: str | None = None,
    max_rounds: int = MAX_ROUNDS,
) -> DebateOutcome:
    """Run the multi-round debate for a single candidate.

    On graceful failures (BudgetExceeded, SchemaValidationFailure) we return a
    DebateOutcome with `deferred=True` rather than raising, so the Pod can
    still emit a partial PodOutput.
    """
    task_id = task_id or str(uuid.uuid4())
    rounds: list[DebateRound] = []
    total_tokens = 0
    converged = False
    fatal_unresolved = False

    try:
        # ----- Round 1: parallel, no cross-visibility -----
        import asyncio  # noqa: PLC0415 — local to keep top-level imports tidy

        innovator_t = asyncio.create_task(
            innovator_round("pod_a", candidate, triage, [], None, llm_workhorse)
        )
        critic_t = asyncio.create_task(
            critic_round(candidate, triage, None, [], llm_workhorse)
        )
        (r1_props, t_innov), (r1_attacks, t_crit) = await asyncio.gather(
            innovator_t, critic_t
        )
        total_tokens += t_innov + t_crit
        rounds.append(
            DebateRound(round_index=1, proposals=r1_props, attacks=r1_attacks)
        )

        if max_rounds <= 1 or _new_serious_attacks([], r1_attacks) == []:
            # Already converged after round 1
            converged = True
        else:
            # ----- Round 2: cross-attack and rebuttals -----
            r2_props, t_innov2 = await innovator_round(
                "pod_a", candidate, triage, r1_props, r1_attacks, llm_workhorse
            )
            total_tokens += t_innov2
            r2_attacks, t_crit2 = await critic_round(
                candidate, triage, r2_props, r1_attacks, llm_workhorse
            )
            total_tokens += t_crit2
            r2_rebuttals, t_rebut = await innovator_rebut(
                candidate, triage, r2_props, r2_attacks, llm_workhorse
            )
            total_tokens += t_rebut
            rounds.append(
                DebateRound(
                    round_index=2,
                    proposals=r2_props,
                    attacks=r2_attacks,
                    rebuttals=r2_rebuttals,
                )
            )

            new_serious = _new_serious_attacks(r1_attacks, r2_attacks)
            converged = len(new_serious) == 0
            fatal_unresolved = _has_unresolved_fatal(r2_attacks, r2_rebuttals)

            # ----- Round 3 (conditional) -----
            if not converged and fatal_unresolved and max_rounds >= 3:
                r3_attacks, t_crit3 = await critic_round(
                    candidate,
                    triage,
                    r2_props,
                    r1_attacks + r2_attacks,
                    llm_workhorse,
                    final_round_only_unresolved=True,
                )
                total_tokens += t_crit3
                r3_rebuttals, t_rebut3 = await innovator_rebut(
                    candidate, triage, r2_props, r3_attacks, llm_workhorse
                )
                total_tokens += t_rebut3
                rounds.append(
                    DebateRound(
                        round_index=3,
                        proposals=[],
                        attacks=r3_attacks,
                        rebuttals=r3_rebuttals,
                    )
                )
                converged = len(_new_serious_attacks(r2_attacks, r3_attacks)) == 0
                fatal_unresolved = _has_unresolved_fatal(r3_attacks, r3_rebuttals)
    except (BudgetExceeded, SchemaValidationFailure) as e:
        log.warning("debate truncated for %s: %s", candidate.full_name, e)
        return _wrap_partial(candidate, rounds, total_tokens, f"truncated: {e!s}")

    # ----- Director synthesis -----
    try:
        report, t_dir = await director_synthesis(
            task_id, candidate, rounds, converged, fatal_unresolved, llm_director
        )
        total_tokens += t_dir
    except (BudgetExceeded, SchemaValidationFailure) as e:
        log.warning(
            "director synthesis failed for %s: %s — emitting DEFER outcome",
            candidate.full_name,
            e,
        )
        return _wrap_partial(candidate, rounds, total_tokens, f"director-failed: {e!s}")

    deferred = report is None
    return DebateOutcome(
        candidate_full_name=candidate.full_name,
        rounds=rounds,
        converged=converged,
        fatal_unresolved=fatal_unresolved,
        artifact=report,
        deferred=deferred,
        tokens_consumed=total_tokens,
        note=None if not deferred else "director_returned_DEFER",
    )
