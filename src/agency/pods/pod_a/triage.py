"""Triage: one LLM call per CandidateRepo, returns a TriageVerdict.

This is intentionally a separate prompt from the Innovator's. Triage is a
fast, cheap pre-filter that drops obviously unsuitable candidates before the
expensive multi-round debate stage runs.

Drop policy: any score ≤ 2 sets `kill_reason`.
"""
from __future__ import annotations

import logging
from typing import cast

from agency.llm import TokenCountedLLM
from agency.state import CandidateRepo, TriageVerdict

log = logging.getLogger(__name__)


_TRIAGE_SYSTEM_PROMPT = """You are the Pod A (OSS Scout) triage agent in agency-runtime.

Your job is to score one open-source repository on three dimensions and decide
whether it's worth a full multi-round debate. You are a pre-filter, not a final
judge — the debate stage will produce the actual recommendation.

Score each dimension 1–5 (integers only):
  - commercial_potential: could a real buyer pay for value built on top of this
    project? Consider niche pain, willingness-to-pay signals, and whether the
    project itself is the product or a dependency a product could use.
  - implementation_quality: how mature is the codebase? Use stars, activity
    pattern, contributor diversity, and the README excerpt as evidence.
  - market_adjacency: how close is this to known commercial categories where
    monetization paths already exist (devtools, data/ML infra, plugins)?

Also produce:
  - primary_concept: one phrase (≤80 chars) summarizing what this project IS.
    Not what it could become — what it is now.
  - kill_reason: a string explaining why to drop the candidate, OR null.
    Set kill_reason if ANY score is 2 or lower, or if the project is so
    dependent on a single vendor / so unmaintained / so off-topic that
    debating it would waste budget.

Constraints:
  - Do not fabricate facts not present in the input. If you don't have enough
    information, prefer a low score with kill_reason="insufficient evidence".
  - Output JSON matching the schema. No prose, no markdown, no preamble.
"""

# Per-call hard caps (Layer 1 circuit breaker, see CLAUDE.md).
TRIAGE_MAX_INPUT_TOKENS = 1500
TRIAGE_MAX_OUTPUT_TOKENS = 300

# A score at or below this on any axis triggers an automatic kill_reason.
DROP_THRESHOLD = 2


def _format_user_prompt(candidate: CandidateRepo) -> str:
    return (
        f"Repository: {candidate.full_name}\n"
        f"URL: {candidate.url}\n"
        f"Stars: {candidate.stars}\n"
        f"Last pushed: {candidate.last_pushed.isoformat()}\n"
        f"License: {candidate.license}\n"
        f"Primary language: {candidate.primary_language}\n"
        f"Open issues: {candidate.open_issues}\n"
        f"Top-contributor concentration: {candidate.contributor_concentration:.2f}\n"
        f"Description: {candidate.description}\n"
        f"\nREADME excerpt (first {len(candidate.readme_excerpt)} chars):\n"
        f"{candidate.readme_excerpt}\n"
    )


def _enforce_drop_threshold(verdict: TriageVerdict) -> TriageVerdict:
    """Apply the drop policy after the LLM responds.

    The LLM is instructed to set kill_reason itself, but we don't trust it to
    enforce the threshold consistently — so we do it here as a hard rule.
    """
    if verdict.kill_reason is not None:
        return verdict
    low = min(
        verdict.commercial_potential,
        verdict.implementation_quality,
        verdict.market_adjacency,
    )
    if low <= DROP_THRESHOLD:
        return verdict.model_copy(
            update={"kill_reason": f"score {low} on at least one axis (≤{DROP_THRESHOLD})"}
        )
    return verdict


async def triage_candidate(
    candidate: CandidateRepo,
    llm: TokenCountedLLM,
) -> TriageVerdict:
    """Score one candidate and return a TriageVerdict (kill_reason set if dropped)."""
    user = _format_user_prompt(candidate)
    output, _tokens = await llm.complete(
        system=_TRIAGE_SYSTEM_PROMPT,
        user=user,
        schema=TriageVerdict,
        max_input_tokens=TRIAGE_MAX_INPUT_TOKENS,
        max_output_tokens=TRIAGE_MAX_OUTPUT_TOKENS,
    )
    verdict = cast(TriageVerdict, output)
    return _enforce_drop_threshold(verdict)


def composite_score(verdict: TriageVerdict) -> float:
    """Single number used to rank survivors before debate.

    Weights commercial_potential and market_adjacency slightly higher than
    implementation_quality, since Pod A's whole purpose is monetization
    surface, not engineering elegance.
    """
    return (
        0.4 * verdict.commercial_potential
        + 0.4 * verdict.market_adjacency
        + 0.2 * verdict.implementation_quality
    )
