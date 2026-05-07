"""Tests for Pod A debate orchestration."""
from __future__ import annotations

from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.pods.pod_a.debate import (
    _has_unresolved_fatal,
    _new_serious_attacks,
    run_debate,
)
from tests.pods.conftest import (
    StubLLM,
    attack_list,
    make_attack,
    make_candidate,
    make_proposal,
    make_quality_report,
    make_rebuttal,
    make_triage_verdict,
    proposal_list,
    rebuttal_list,
)

# ---------------------------------------------------------------------------
# _new_serious_attacks
# ---------------------------------------------------------------------------


def test_new_serious_attacks_empty_prev() -> None:
    curr = [make_attack(severity="medium")]
    assert len(_new_serious_attacks([], curr)) == 1


def test_new_serious_attacks_same_claim_not_new() -> None:
    attack = make_attack(severity="medium")
    assert _new_serious_attacks([attack], [attack]) == []


def test_new_serious_attacks_low_severity_ignored() -> None:
    curr = [make_attack(severity="low")]
    assert _new_serious_attacks([], curr) == []


def test_new_serious_attacks_different_claim_is_new() -> None:
    prev = [make_attack(severity="medium")]
    curr_attack = make_attack(severity="high")
    curr_attack = curr_attack.model_copy(update={"claim": "Different flaw"})
    assert len(_new_serious_attacks([prev[0]], [curr_attack])) == 1


# ---------------------------------------------------------------------------
# _has_unresolved_fatal
# ---------------------------------------------------------------------------


def test_has_unresolved_fatal_no_fatals() -> None:
    attacks = [make_attack(severity="high")]
    assert not _has_unresolved_fatal(attacks, [])


def test_has_unresolved_fatal_unaddressed() -> None:
    fatal = make_attack(fatal=True, target="p1")
    assert _has_unresolved_fatal([fatal], [])


def test_has_unresolved_fatal_addressed_by_non_conceding_rebuttal() -> None:
    fatal = make_attack(fatal=True, target="p1")
    rebuttal = make_rebuttal(target="p1", concedes=False)
    assert not _has_unresolved_fatal([fatal], [rebuttal])


def test_has_unresolved_fatal_conceding_rebuttal_still_unresolved() -> None:
    fatal = make_attack(fatal=True, target="p1")
    rebuttal = make_rebuttal(target="p1", concedes=True)
    assert _has_unresolved_fatal([fatal], [rebuttal])


# ---------------------------------------------------------------------------
# run_debate — happy paths
# ---------------------------------------------------------------------------


async def test_run_debate_converges_after_round1_with_no_fatal_attacks() -> None:
    """Round 1 critic returns no medium+ attacks → converged immediately."""
    candidate = make_candidate()
    triage = make_triage_verdict()
    report = make_quality_report()

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),  # innovator R1
            attack_list(),  # critic R1 (empty → converged)
        ]
    )
    # director uses schema=None → expects a JSON string, not a Pydantic model
    llm_director = StubLLM([report.model_dump_json()])

    outcome = await run_debate(candidate, triage, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.converged is True
    assert outcome.deferred is False
    assert outcome.artifact is not None
    assert len(outcome.rounds) == 1


async def test_run_debate_fatal_unresolved_produces_defer_outcome() -> None:
    """Director returns DEFER (plain text) → outcome.deferred=True, artifact=None."""
    candidate = make_candidate()
    triage = make_triage_verdict()
    fatal_attack = make_attack(fatal=True)

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),  # innovator R1
            attack_list(fatal_attack),  # critic R1 → fatal → no convergence
            proposal_list(make_proposal()),  # innovator R2 (rebuts/revises)
            attack_list(fatal_attack),  # critic R2 → still fatal
            rebuttal_list(make_rebuttal(concedes=True)),  # innovator rebut (concedes)
            # Round 3 (because fatal_unresolved=True after R2)
            attack_list(fatal_attack),  # critic R3
            rebuttal_list(make_rebuttal(concedes=True)),  # innovator rebut R3
        ]
    )
    llm_director = StubLLM(["DEFER"])  # plain text DEFER

    outcome = await run_debate(candidate, triage, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.deferred is True
    assert outcome.artifact is None
    assert outcome.note == "director_returned_DEFER"


async def test_run_debate_budget_exceeded_returns_partial() -> None:
    """BudgetExceeded raised mid-debate → deferred DebateOutcome with note."""
    candidate = make_candidate()
    triage = make_triage_verdict()

    # Fail on the critic's first call (round 1 runs innovator + critic in parallel)
    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),  # innovator R1 succeeds
            BudgetExceeded("out of tokens"),  # critic R1 fails
        ]
    )
    llm_director = StubLLM([])  # should not be called

    outcome = await run_debate(candidate, triage, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.deferred is True
    assert "truncated" in (outcome.note or "")


async def test_run_debate_schema_validation_failure_returns_partial() -> None:
    """SchemaValidationFailure on critic → deferred DebateOutcome."""
    candidate = make_candidate()
    triage = make_triage_verdict()

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),
            SchemaValidationFailure("bad json"),
        ]
    )
    llm_director = StubLLM([])

    outcome = await run_debate(candidate, triage, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.deferred is True
    assert outcome.artifact is None


async def test_run_debate_max_rounds_one_no_round2() -> None:
    """With max_rounds=1, only one round runs regardless of attacks."""
    candidate = make_candidate()
    triage = make_triage_verdict()
    report = make_quality_report()
    fatal_attack = make_attack(fatal=True)

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),  # innovator R1
            attack_list(fatal_attack),  # critic R1
        ]
    )
    # director uses schema=None → expects a JSON string
    llm_director = StubLLM([report.model_dump_json()])

    outcome = await run_debate(
        candidate, triage, llm_workhorse, llm_director, max_rounds=1  # type: ignore[arg-type]
    )

    assert len(outcome.rounds) == 1
    assert outcome.converged is True  # forced converged after max_rounds=1
    assert outcome.deferred is False
    assert outcome.artifact is not None
