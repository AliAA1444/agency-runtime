"""Per-finding patch debate orchestration for Pod B.

Mirrors pod_a/debate.py but produces PatchProposal artifacts.
  Round 1: Innovator (as fixer) generates patch proposals; Critic attacks them.
           Both run in parallel with no cross-visibility.
  Round 2: Innovator revises; Critic produces targeted attacks.
  Round 3: Conditional — only when not converged AND ≥1 fatal attack remains.
  Director synthesis produces a PatchProposal or DEFER.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.llm import TokenCountedLLM
from agency.state import (
    Attack,
    AttackList,
    ChangedFile,
    DebateOutcome,
    DebateRound,
    PatchProposal,
    Proposal,
    ProposalList,
    Rebuttal,
    RebuttalList,
    TriagedFinding,
)

log = logging.getLogger(__name__)

INNOVATOR_MAX_INPUT = 1500
INNOVATOR_MAX_OUTPUT = 600
CRITIC_MAX_INPUT = 1500
CRITIC_MAX_OUTPUT = 600
DIRECTOR_MAX_INPUT = 8000
DIRECTOR_MAX_OUTPUT = 2000

MAX_ROUNDS = 3


# --- System-prompt loading (cached at module init) -------------------------


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / ".claude" / "agents").is_dir():
            return parent
    raise RuntimeError(
        f"could not locate .claude/agents/ relative to {here}"
    )


def _strip_frontmatter(text: str) -> str:
    return re.sub(r"\A---\n.*?\n---\n+", "", text, count=1, flags=re.DOTALL)


def _load_prompt(name: str) -> str:
    path = _project_root() / ".claude" / "agents" / f"{name}.md"
    return _strip_frontmatter(path.read_text(encoding="utf-8")).strip()


INNOVATOR_SYSTEM = _load_prompt("innovator")
CRITIC_SYSTEM = _load_prompt("critic")
DIRECTOR_SYSTEM = _load_prompt("director")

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
    "and nothing else. Otherwise respond with the PatchProposal JSON object."
)


# --- Helpers ---------------------------------------------------------------


def _serialize_proposals(proposals: list[Proposal]) -> str:
    return ProposalList(proposals=proposals).model_dump_json(indent=2)


def _serialize_attacks(attacks: list[Attack]) -> str:
    return AttackList(attacks=attacks).model_dump_json(indent=2)


def _serialize_target(triaged: TriagedFinding, file: ChangedFile) -> str:
    f = triaged.finding
    return (
        f"pod_context: pod_b\n"
        f"target.repo_file: {f.file_path}\n"
        f"target.language: {file.language}\n"
        f"target.vulnerability_class: {f.rule_id}\n"
        f"target.severity: {f.severity}\n"
        f"target.classification: {triaged.classification}\n"
        f"target.message: {f.message}\n"
        f"target.line_start: {f.line_start}\n"
        f"target.line_end: {f.line_end}\n"
        f"\nCode snippet:\n{f.code_snippet}\n"
        f"\nFile excerpt (post-change):\n{file.full_content_excerpt[:1000]}\n"
        f"\nDiff hunks:\n" + "\n".join(file.diff_hunks[:3]) + "\n"
    )


def _drop_attacks_without_falsifiable_test(attacks: list[Attack]) -> list[Attack]:
    return [a for a in attacks if a.falsifiable_test.strip()]


_SEVERITY_RANK: dict[str, int] = {"low": 0, "medium": 1, "high": 2, "fatal": 3}


def _new_serious_attacks(prev: list[Attack], curr: list[Attack]) -> list[Attack]:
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
    rebutted_proposals = {r.target_proposal_id for r in rebuttals if not r.concedes}
    return any(a.target_proposal_id not in rebutted_proposals for a in fatal)


# --- Per-round agent calls -------------------------------------------------


async def innovator_round(
    triaged: TriagedFinding,
    file: ChangedFile,
    prior_proposals: list[Proposal],
    prior_attacks: list[Attack] | None,
    llm: TokenCountedLLM,
) -> tuple[list[Proposal], int]:
    user_parts = [_serialize_target(triaged, file)]
    if prior_attacks is not None:
        user_parts.append("\nYour Round 1 proposals:\n" + _serialize_proposals(prior_proposals))
        user_parts.append("\nCritic attacks to address:\n" + _serialize_attacks(prior_attacks))
        user_parts.append(
            "\nProduce 1–3 revised patch proposals that address the attacks. "
            'Same JSON wrapper {"proposals": [...]}.'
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
    triaged: TriagedFinding,
    file: ChangedFile,
    target_proposals: list[Proposal] | None,
    prior_attacks: list[Attack],
    llm: TokenCountedLLM,
    *,
    final_round_only_unresolved: bool = False,
) -> tuple[list[Attack], int]:
    user_parts = [_serialize_target(triaged, file)]
    if target_proposals is None:
        user_parts.append(
            "\nNo proposals are available yet (Round 1). "
            "Attack the task-level approach: surface risks of the proposed patch. "
            "Use 'task' as target_proposal_id for task-level attacks."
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
    triaged: TriagedFinding,
    file: ChangedFile,
    proposals: list[Proposal],
    attacks: list[Attack],
    llm: TokenCountedLLM,
) -> tuple[list[Rebuttal], int]:
    user = (
        _serialize_target(triaged, file)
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
    triaged: TriagedFinding,
    file: ChangedFile,
    rounds: list[DebateRound],
    converged: bool,
    fatal_unresolved: bool,
    llm: TokenCountedLLM,
) -> tuple[PatchProposal | None, int]:
    """Returns (proposal, tokens). proposal is None when Director outputs DEFER.

    The `file` argument is used to stamp `target_file_sha256` and
    `debate_timestamp` on the returned proposal so execute.py can detect drift.
    These fields are injected post-LLM via dict-then-validate, so the Director
    prompt does not need to produce them.
    """
    f = triaged.finding
    transcript_lines: list[str] = [
        f"task_id: {task_id}",
        "pod: B",
        f"target_file: {f.file_path}",
        f"vulnerability_class: {f.rule_id}",
        f"severity: {f.severity}",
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
        raw_dict = json.loads(text)
        # Inject drift-detection fields not produced by the LLM.
        raw_dict["target_file_sha256"] = file.full_content_sha256
        raw_dict["debate_timestamp"] = datetime.now(UTC).isoformat()
        return PatchProposal.model_validate(raw_dict), tokens
    except (ValidationError, ValueError, TypeError) as e:
        log.warning("Director output failed PatchProposal validation; treating as DEFER: %s", e)
        return None, tokens


# --- Orchestration ---------------------------------------------------------


def _wrap_partial(
    name: str,
    rounds: list[DebateRound],
    tokens: int,
    note: str,
) -> DebateOutcome:
    return DebateOutcome(
        candidate_full_name=name,
        rounds=rounds,
        converged=False,
        fatal_unresolved=True,
        artifact=None,
        deferred=True,
        tokens_consumed=tokens,
        note=note,
    )


async def run_debate(
    triaged: TriagedFinding,
    file: ChangedFile,
    llm_workhorse: TokenCountedLLM,
    llm_director: TokenCountedLLM,
    *,
    task_id: str | None = None,
    max_rounds: int = MAX_ROUNDS,
) -> DebateOutcome:
    """Run the multi-round patch debate for a single security finding."""
    f = triaged.finding
    name = f"{file.path.split('/', 1)[0]}::{f.file_path}::{f.rule_id}"
    task_id = task_id or str(uuid.uuid4())
    rounds: list[DebateRound] = []
    total_tokens = 0
    converged = False
    fatal_unresolved = False

    try:
        # Round 1: parallel, no cross-visibility
        innovator_t = asyncio.create_task(
            innovator_round(triaged, file, [], None, llm_workhorse)
        )
        critic_t = asyncio.create_task(
            critic_round(triaged, file, None, [], llm_workhorse)
        )
        (r1_props, t_innov), (r1_attacks, t_crit) = await asyncio.gather(
            innovator_t, critic_t
        )
        total_tokens += t_innov + t_crit
        rounds.append(DebateRound(round_index=1, proposals=r1_props, attacks=r1_attacks))

        if max_rounds <= 1 or _new_serious_attacks([], r1_attacks) == []:
            converged = True
        else:
            # Round 2: cross-attack and rebuttals
            r2_props, t_innov2 = await innovator_round(
                triaged, file, r1_props, r1_attacks, llm_workhorse
            )
            total_tokens += t_innov2
            r2_attacks, t_crit2 = await critic_round(
                triaged, file, r2_props, r1_attacks, llm_workhorse
            )
            total_tokens += t_crit2
            r2_rebuttals, t_rebut = await innovator_rebut(
                triaged, file, r2_props, r2_attacks, llm_workhorse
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

            # Round 3: conditional
            if not converged and fatal_unresolved and max_rounds >= 3:
                r3_attacks, t_crit3 = await critic_round(
                    triaged,
                    file,
                    r2_props,
                    r1_attacks + r2_attacks,
                    llm_workhorse,
                    final_round_only_unresolved=True,
                )
                total_tokens += t_crit3
                r3_rebuttals, t_rebut3 = await innovator_rebut(
                    triaged, file, r2_props, r3_attacks, llm_workhorse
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
        log.warning("debate truncated for %s: %s", name, e)
        return _wrap_partial(name, rounds, total_tokens, f"truncated: {e!s}")

    # Director synthesis
    try:
        proposal, t_dir = await director_synthesis(
            task_id, triaged, file, rounds, converged, fatal_unresolved, llm_director
        )
        total_tokens += t_dir
    except (BudgetExceeded, SchemaValidationFailure) as e:
        log.warning("director synthesis failed for %s: %s — emitting DEFER outcome", name, e)
        return _wrap_partial(name, rounds, total_tokens, f"director-failed: {e!s}")

    deferred = proposal is None
    return DebateOutcome(
        candidate_full_name=name,
        rounds=rounds,
        converged=converged,
        fatal_unresolved=fatal_unresolved,
        artifact=proposal,
        deferred=deferred,
        tokens_consumed=total_tokens,
        note=None if not deferred else "director_returned_DEFER",
    )
