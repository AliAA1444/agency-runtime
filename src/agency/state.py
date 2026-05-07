"""Pydantic models and the AgencyState TypedDict.

Schema sources:
- Proposal       → .claude/agents/innovator.md
- Attack         → .claude/agents/critic.md
- SupervisorVerdict → .claude/agents/supervisor.md (decision schema)
- Rebuttal       → .claude/workflows/debate-protocol.md (no formal schema is
                    defined upstream; the shape used here is a minimal,
                    forward-compatible contract — see field docs below)
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from .config import DEFAULT_TASK_TOKEN_BUDGET

PodId = Literal["A", "B", "C", "D"]
Decision = Literal["APPROVE", "REJECT", "ESCALATE"]
HumanDecision = Literal["approved", "rejected"]
Severity = Literal["low", "medium", "high", "fatal"]


class Task(BaseModel):
    """A unit of work assigned to a Pod."""

    task_id: str
    pod: PodId
    payload: dict[str, object]
    priority: int = Field(ge=1, le=10)
    deadline: datetime | None = None
    daily_token_budget: int = DEFAULT_TASK_TOKEN_BUDGET


class PodOutput(BaseModel):
    """The structured result a Pod hands to the Supervisor."""

    task_id: str
    pod: PodId
    artifact_type: str
    artifact: dict[str, object]
    debate_transcript_id: str
    tokens_consumed: int
    irreversible_action_proposed: bool


class Proposal(BaseModel):
    """Innovator output. Schema mirrors .claude/agents/innovator.md."""

    proposal_id: str
    payload: dict[str, object]
    reasoning: str = Field(max_length=400)
    confidence: float = Field(ge=0.0, le=1.0)


class Attack(BaseModel):
    """Critic output. Schema mirrors .claude/agents/critic.md.

    The `falsifiable_test` field is mandatory: orchestrator-side validation
    drops attacks that omit it.
    """

    target_proposal_id: str
    severity: Severity
    claim: str = Field(max_length=200)
    evidence: str = Field(max_length=300)
    falsifiable_test: str = Field(max_length=200)


class Rebuttal(BaseModel):
    """Innovator's response to a Critic Attack.

    No formal schema is defined upstream; the fields below are the minimum
    needed to thread a rebuttal back to its target attack and proposal.
    """

    target_proposal_id: str
    response: str = Field(max_length=400)
    concedes: bool


class SupervisorVerdict(BaseModel):
    """Supervisor decision. Schema mirrors .claude/agents/supervisor.md."""

    decision: Decision
    reasoning: str = Field(max_length=200)
    flagged_concerns: list[str] = Field(default_factory=list, max_length=5)


# --- Pod A: OSS Scout schemas ---------------------------------------------

FocusArea = Literal["developer-tools", "data-infra", "ml-tooling"]


class CandidateRepo(BaseModel):
    """A GitHub repository surfaced by the Pod A scout."""

    full_name: str
    url: str
    stars: int
    last_pushed: datetime
    license: str
    primary_language: str
    contributor_concentration: float = Field(ge=0.0, le=1.0)
    open_issues: int
    description: str
    readme_excerpt: str = Field(max_length=2000)


class TriageVerdict(BaseModel):
    """One-LLM-call scoring of a CandidateRepo. kill_reason set when dropped."""

    commercial_potential: int = Field(ge=1, le=5)
    implementation_quality: int = Field(ge=1, le=5)
    market_adjacency: int = Field(ge=1, le=5)
    primary_concept: str = Field(max_length=80)
    kill_reason: str | None = None


class ProposalList(BaseModel):
    """Wrapper for Innovator's array output (json_object response_format)."""

    proposals: list[Proposal]


class AttackList(BaseModel):
    """Wrapper for Critic's array output. Empty list is a valid signal."""

    attacks: list[Attack]


class RebuttalList(BaseModel):
    """Wrapper for Innovator rebuttals."""

    rebuttals: list[Rebuttal]


class CommercializationPath(BaseModel):
    path: str
    pricing_model: Literal["saas", "license", "service", "plugin"]
    confidence: float = Field(ge=0.0, le=1.0)
    fatal_attacks_unresolved: bool


class QualityReportPricingHypothesis(BaseModel):
    model: str
    price_usd: float
    volume_assumption: str
    gross_margin_pct: float
    critic_survivability: Literal["survived", "partially_rebutted", "contested"]


class QualityReport(BaseModel):
    """Pod A Director-synthesized artifact (per .claude/agents/director.md)."""

    artifact_type: Literal["QualityReport"] = "QualityReport"
    pod: Literal["A"] = "A"
    task_id: str
    project: str
    quality_score: float = Field(ge=0.0, le=1.0)
    commercialization_paths: list[CommercializationPath] = Field(default_factory=list)
    pricing_hypotheses: list[QualityReportPricingHypothesis] = Field(default_factory=list)
    high_signal_agreements: list[str] = Field(default_factory=list)
    unresolved_disagreements: list[str] = Field(default_factory=list)
    supervisor_recommended_action: Literal["APPROVE", "ESCALATE"]
    follow_up_suggestion: dict[str, Any] | None = None


# --- Pod B: Security Auditor schemas --------------------------------------

SecurityLanguage = Literal["python", "javascript", "typescript", "go", "rust", "other"]
AnalysisTool = Literal["semgrep", "bandit", "gosec"]
FindingSeverity = Literal["info", "low", "medium", "high", "critical"]
FindingClassification = Literal["false_positive", "low_severity", "requires_review", "critical"]


class ChangedFile(BaseModel):
    """One changed file from a GitHub commit diff."""

    path: str
    language: SecurityLanguage
    diff_hunks: list[str]
    full_content_excerpt: str = Field(max_length=4096)
    changed_line_ranges: list[tuple[int, int]]
    full_content_sha256: str = ""


class Finding(BaseModel):
    """A static-analysis finding deduplicated by fingerprint."""

    rule_id: str
    tool: AnalysisTool
    severity: FindingSeverity
    file_path: str
    line_start: int
    line_end: int
    message: str
    code_snippet: str = Field(max_length=500)
    fingerprint: str


class TriagedFinding(BaseModel):
    """LLM-classified finding."""

    finding: Finding
    classification: FindingClassification
    reasoning: str
    confidence: float = Field(ge=0.0, le=1.0)


class TestPlan(BaseModel):
    unit_tests: list[str]
    integration_tests: list[str]
    manual_verification_steps: list[str]


class PatchProposal(BaseModel):
    """Pod B Director-synthesized artifact (per .claude/agents/director.md)."""

    artifact_type: Literal["PatchProposal"] = "PatchProposal"
    pod: Literal["B"] = "B"
    task_id: str
    target_file: str
    vulnerability_class: str
    cve_reference: str | None = None
    patch_description: str
    diff_text: str
    test_plan: TestPlan
    files_modified: list[str]
    introduces_dependencies: bool
    risk_assessment: Literal["low", "medium", "high"]
    high_signal_agreements: list[str] = Field(default_factory=list)
    unresolved_disagreements: list[str] = Field(default_factory=list)
    supervisor_recommended_action: Literal["APPROVE", "ESCALATE"]
    # Drift detection: stamped by run_debate after Director synthesis.
    # Empty string means the field was not set (e.g. legacy or test fixtures).
    target_file_sha256: str = ""
    debate_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


# --- Shared debate schemas ------------------------------------------------


class DebateRound(BaseModel):
    """One round of an Innovator/Critic exchange."""

    round_index: int
    proposals: list[Proposal] = Field(default_factory=list)
    attacks: list[Attack] = Field(default_factory=list)
    rebuttals: list[Rebuttal] = Field(default_factory=list)


class DebateOutcome(BaseModel):
    """Result of run_debate for one candidate or security finding."""

    candidate_full_name: str
    rounds: list[DebateRound]
    converged: bool
    fatal_unresolved: bool
    artifact: QualityReport | PatchProposal | None  # None when DEFER or partial
    deferred: bool = False
    tokens_consumed: int = 0
    note: str | None = None


# --- Shared state ----------------------------------------------------------


class AgencyState(TypedDict, total=False):
    """LangGraph shared state.

    Keys are intentionally narrow. Adding fields here is a structural change
    and should be paired with a migration plan for any in-flight checkpoints.
    """

    task: Task
    pod_output: PodOutput | None
    pending_supervisor_verdict: SupervisorVerdict | None
    human_decision: HumanDecision | None
    executed_action: dict[str, Any] | None
    tokens_consumed: int
    error: str | None
