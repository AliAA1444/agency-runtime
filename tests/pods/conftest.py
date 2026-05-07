"""Shared fixtures for Pod A tests."""
from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

import agency.pods.pod_a.runtime as _runtime
from agency.circuit_breakers import InMemoryShiftBudget
from agency.pods.pod_a.transcripts import InMemoryTranscriptStore
from agency.state import (
    Attack,
    AttackList,
    CandidateRepo,
    DebateOutcome,
    Proposal,
    ProposalList,
    QualityReport,
    Rebuttal,
    RebuttalList,
    TriageVerdict,
)

# ---------------------------------------------------------------------------
# Runtime fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def inmemory_runtime() -> Any:
    """Set InMemory ShiftBudget and TranscriptStore; reset after each test."""
    prev_sb = _runtime._shift_budget
    prev_ts = _runtime._transcript_store
    _runtime.set_shift_budget(InMemoryShiftBudget(10_000_000))
    _runtime.set_transcript_store(InMemoryTranscriptStore())
    yield
    _runtime._shift_budget = prev_sb
    _runtime._transcript_store = prev_ts


# ---------------------------------------------------------------------------
# Mock GitHub transport
# ---------------------------------------------------------------------------


def _make_github_item(
    full_name: str,
    stars: int = 1000,
    language: str = "python",
    pushed_at: str = "2025-11-01T00:00:00Z",
    license_id: str = "mit",
    description: str = "A test repo",
) -> dict[str, Any]:
    owner, repo = full_name.split("/", 1)
    return {
        "full_name": full_name,
        "html_url": f"https://github.com/{full_name}",
        "stargazers_count": stars,
        "language": language,
        "pushed_at": pushed_at,
        "license": {"spdx_id": license_id},
        "open_issues_count": 5,
        "description": description,
    }


class MockGitHubTransport(httpx.AsyncBaseTransport):
    """Intercepts GitHub API calls and returns canned responses."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        readme: str = "# README",
        contributors: list[dict[str, Any]] | None = None,
    ) -> None:
        self.items = items
        self.readme = readme
        self.contributors = contributors or [{"login": "user1", "contributions": 100}]
        self.search_calls = 0
        self.contributor_calls = 0
        self.readme_calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/search/repositories" in url:
            self.search_calls += 1
            return httpx.Response(
                200,
                content=json.dumps(
                    {"items": self.items, "total_count": len(self.items)}
                ).encode(),
                headers={"content-type": "application/json"},
            )
        if "/contributors" in url:
            self.contributor_calls += 1
            return httpx.Response(
                200,
                content=json.dumps(self.contributors).encode(),
                headers={"content-type": "application/json"},
            )
        if "/readme" in url:
            self.readme_calls += 1
            content = base64.b64encode(self.readme.encode()).decode()
            return httpx.Response(
                200,
                content=json.dumps({"content": content, "encoding": "base64"}).encode(),
                headers={"content-type": "application/json"},
            )
        return httpx.Response(404, content=b'{"message":"not found"}')


# ---------------------------------------------------------------------------
# Stub LLM
# ---------------------------------------------------------------------------


class StubLLM:
    """Drop-in for TokenCountedLLM. Returns pre-scripted responses."""

    def __init__(self, responses: list[Any]) -> None:
        self._queue = list(responses)

    async def complete(
        self,
        system: str,
        user: str,
        *,
        schema: Any = None,
        max_input_tokens: int = 1500,
        max_output_tokens: int = 500,
        temperature: float = 0.0,
    ) -> tuple[Any, int]:
        if not self._queue:
            raise AssertionError("StubLLM ran out of responses")
        resp = self._queue.pop(0)
        if isinstance(resp, BaseException):
            raise resp
        return resp, 10


# ---------------------------------------------------------------------------
# Canonical test objects
# ---------------------------------------------------------------------------


def make_candidate(full_name: str = "owner/repo") -> CandidateRepo:
    return CandidateRepo(
        full_name=full_name,
        url=f"https://github.com/{full_name}",
        stars=1000,
        last_pushed=datetime(2025, 11, 1, tzinfo=UTC),
        license="mit",
        primary_language="python",
        contributor_concentration=0.5,
        open_issues=5,
        description="A test repo",
        readme_excerpt="# README\nsome content",
    )


def make_triage_verdict(
    commercial_potential: int = 4,
    implementation_quality: int = 4,
    market_adjacency: int = 4,
    primary_concept: str = "a test concept",
    kill_reason: str | None = None,
) -> TriageVerdict:
    return TriageVerdict(
        commercial_potential=commercial_potential,
        implementation_quality=implementation_quality,
        market_adjacency=market_adjacency,
        primary_concept=primary_concept,
        kill_reason=kill_reason,
    )


def make_quality_report(
    task_id: str = "t1",
    project: str = "owner/repo",
    quality_score: float = 0.75,
    action: str = "APPROVE",
) -> QualityReport:
    return QualityReport(
        task_id=task_id,
        project=project,
        quality_score=quality_score,
        supervisor_recommended_action=action,  # type: ignore[arg-type]
    )


def make_debate_outcome(
    full_name: str = "owner/repo",
    converged: bool = True,
    fatal_unresolved: bool = False,
    deferred: bool = False,
    task_id: str = "t1",
) -> DebateOutcome:
    report = None if deferred else make_quality_report(task_id=task_id, project=full_name)
    return DebateOutcome(
        candidate_full_name=full_name,
        rounds=[],
        converged=converged,
        fatal_unresolved=fatal_unresolved,
        artifact=report,
        deferred=deferred,
        tokens_consumed=30,
    )


def make_proposal(proposal_id: str = "p1") -> Proposal:
    return Proposal(
        proposal_id=proposal_id,
        payload={"idea": "sell it"},
        reasoning="This seems good",
        confidence=0.8,
    )


def make_attack(
    target: str = "p1",
    severity: str = "medium",
    fatal: bool = False,
) -> Attack:
    sev = "fatal" if fatal else severity
    return Attack(
        target_proposal_id=target,
        severity=sev,  # type: ignore[arg-type]
        claim="This has a flaw",
        evidence="No evidence for the reasoning",
        falsifiable_test="Add a competitor analysis and re-score",
    )


def make_rebuttal(target: str = "p1", concedes: bool = False) -> Rebuttal:
    return Rebuttal(
        target_proposal_id=target,
        response="We addressed this already",
        concedes=concedes,
    )


def proposal_list(*proposals: Proposal) -> ProposalList:
    return ProposalList(proposals=list(proposals))


def attack_list(*attacks: Attack) -> AttackList:
    return AttackList(attacks=list(attacks))


def rebuttal_list(*rebuttals: Rebuttal) -> RebuttalList:
    return RebuttalList(rebuttals=list(rebuttals))
