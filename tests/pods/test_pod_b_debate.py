"""Tests for Pod B patch debate orchestration."""
from __future__ import annotations

from agency.exceptions import BudgetExceeded, SchemaValidationFailure
from agency.pods.pod_b.debate import run_debate
from agency.state import ChangedFile, Finding, PatchProposal, TestPlan, TriagedFinding
from tests.pods.conftest import (
    StubLLM,
    attack_list,
    make_attack,
    make_proposal,
    make_rebuttal,
    proposal_list,
    rebuttal_list,
)


def _make_finding(file_path: str = "src/app.py") -> Finding:
    return Finding(
        rule_id="python.sql-injection",
        tool="semgrep",
        severity="critical",
        file_path=file_path,
        line_start=10,
        line_end=10,
        message="SQL injection vulnerability",
        code_snippet="cursor.execute(f'SELECT * FROM users WHERE id={user_id}')",
        fingerprint="a" * 64,
    )


def _make_triaged(file_path: str = "src/app.py") -> TriagedFinding:
    return TriagedFinding(
        finding=_make_finding(file_path),
        classification="critical",
        reasoning="Exploitable SQL injection",
        confidence=0.95,
    )


def _make_changed_file(path: str = "src/app.py") -> ChangedFile:
    return ChangedFile(
        path=path,
        language="python",
        diff_hunks=["@@ -8,3 +8,5 @@\n+user_id = request.args.get('id')"],
        full_content_excerpt="import sqlite3\ncursor.execute(f'SELECT * FROM users WHERE id={user_id}')\n",
        changed_line_ranges=[(8, 12)],
    )


def _make_patch_proposal(task_id: str = "t1") -> PatchProposal:
    return PatchProposal(
        task_id=task_id,
        target_file="src/app.py",
        vulnerability_class="SQL injection",
        patch_description="Use parameterized queries",
        diff_text="--- a/src/app.py\n+++ b/src/app.py\n-cursor.execute(f'...')\n+cursor.execute('...', (user_id,))",
        test_plan=TestPlan(
            unit_tests=["test_parameterized_query"],
            integration_tests=[],
            manual_verification_steps=["Verify with SQLMap"],
        ),
        files_modified=["src/app.py"],
        introduces_dependencies=False,
        risk_assessment="high",
        high_signal_agreements=["Parameterization prevents injection"],
        unresolved_disagreements=[],
        supervisor_recommended_action="ESCALATE",
    )


# ---------------------------------------------------------------------------
# Happy path — convergence after R1
# ---------------------------------------------------------------------------


async def test_run_debate_converges_after_round1() -> None:
    """R1 critic returns no attacks → converged immediately, PatchProposal returned."""
    triaged = _make_triaged()
    file = _make_changed_file()
    patch = _make_patch_proposal()

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),  # innovator R1
            attack_list(),  # critic R1 (empty → converged)
        ]
    )
    llm_director = StubLLM([patch.model_dump_json()])

    outcome = await run_debate(triaged, file, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.converged is True
    assert outcome.deferred is False
    assert isinstance(outcome.artifact, PatchProposal)
    assert len(outcome.rounds) == 1


# ---------------------------------------------------------------------------
# Fatal unresolved → Director synthesizes
# ---------------------------------------------------------------------------


async def test_run_debate_fatal_unresolved_produces_high_risk_patch() -> None:
    triaged = _make_triaged()
    file = _make_changed_file()
    patch = _make_patch_proposal()
    fatal_attack = make_attack(fatal=True)

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),  # innovator R1
            attack_list(fatal_attack),  # critic R1 → fatal
            proposal_list(make_proposal()),  # innovator R2
            attack_list(fatal_attack),  # critic R2 → still fatal
            rebuttal_list(make_rebuttal(concedes=True)),  # innovator rebut R2 (concedes)
            # Round 3
            attack_list(fatal_attack),  # critic R3
            rebuttal_list(make_rebuttal(concedes=True)),  # innovator rebut R3
        ]
    )
    llm_director = StubLLM([patch.model_dump_json()])

    outcome = await run_debate(triaged, file, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert isinstance(outcome.artifact, PatchProposal)
    assert len(outcome.rounds) >= 2


# ---------------------------------------------------------------------------
# Director returns DEFER
# ---------------------------------------------------------------------------


async def test_run_debate_director_defer() -> None:
    triaged = _make_triaged()
    file = _make_changed_file()

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),
            attack_list(),  # converged R1
        ]
    )
    llm_director = StubLLM(["DEFER"])

    outcome = await run_debate(triaged, file, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.deferred is True
    assert outcome.artifact is None
    assert outcome.note == "director_returned_DEFER"


# ---------------------------------------------------------------------------
# BudgetExceeded mid-debate
# ---------------------------------------------------------------------------


async def test_run_debate_budget_exceeded_returns_partial() -> None:
    triaged = _make_triaged()
    file = _make_changed_file()

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),  # innovator R1 succeeds
            BudgetExceeded("out of tokens"),  # critic R1 fails
        ]
    )
    llm_director = StubLLM([])

    outcome = await run_debate(triaged, file, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.deferred is True
    assert "truncated" in (outcome.note or "")


# ---------------------------------------------------------------------------
# SchemaValidationFailure on critic
# ---------------------------------------------------------------------------


async def test_run_debate_schema_failure_returns_partial() -> None:
    triaged = _make_triaged()
    file = _make_changed_file()

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),
            SchemaValidationFailure("bad json"),
        ]
    )
    llm_director = StubLLM([])

    outcome = await run_debate(triaged, file, llm_workhorse, llm_director)  # type: ignore[arg-type]

    assert outcome.deferred is True
    assert outcome.artifact is None


# ---------------------------------------------------------------------------
# max_rounds=1
# ---------------------------------------------------------------------------


async def test_run_debate_max_rounds_one() -> None:
    triaged = _make_triaged()
    file = _make_changed_file()
    patch = _make_patch_proposal()
    fatal_attack = make_attack(fatal=True)

    llm_workhorse = StubLLM(
        [
            proposal_list(make_proposal()),
            attack_list(fatal_attack),  # critic R1
        ]
    )
    llm_director = StubLLM([patch.model_dump_json()])

    outcome = await run_debate(triaged, file, llm_workhorse, llm_director, max_rounds=1)  # type: ignore[arg-type]

    assert len(outcome.rounds) == 1
    assert outcome.converged is True
    assert outcome.deferred is False
    assert isinstance(outcome.artifact, PatchProposal)
