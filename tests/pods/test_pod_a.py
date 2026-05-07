"""End-to-end Pod A node tests through the real LangGraph graph."""
from __future__ import annotations

from unittest.mock import AsyncMock

from langgraph.checkpoint.memory import InMemorySaver

from agency.graph import build_agency_graph, default_invoke_config
from agency.state import Task
from tests.pods.conftest import (
    make_candidate,
    make_debate_outcome,
    make_triage_verdict,
)

# Must exceed DEBATE_RESERVE_TOKENS (80_000) so the pre-debate budget check passes.
_COMFORTABLE_BUDGET = 500_000
# Per-debate stub LLM emits 10 tokens per call × ~7 calls max ≈ 70 tokens.
_MAX_EXPECTED_TOKENS_PER_CANDIDATE = 500
_MAX_EXPECTED_TOKENS_5_CANDIDATES = _MAX_EXPECTED_TOKENS_PER_CANDIDATE * 5


def _make_task(
    *,
    pod: str = "A",
    payload: dict | None = None,
    daily_token_budget: int = _COMFORTABLE_BUDGET,
) -> Task:
    # force_decision="APPROVE" avoids real LLM calls in pod-level tests.
    # Supervisor decision quality is tested separately in test_supervisor.py.
    default_payload: dict[str, object] = {
        "focus_area": "ml-tooling",
        "force_decision": "APPROVE",
    }
    return Task(
        task_id="t1",
        pod=pod,  # type: ignore[arg-type]
        payload=payload if payload is not None else default_payload,
        priority=5,
        daily_token_budget=daily_token_budget,
    )


async def _invoke_pod_a(task: Task) -> dict:
    graph = build_agency_graph(InMemorySaver())
    cfg = default_invoke_config("test-pod-a-1")
    return await graph.ainvoke({"task": task}, cfg)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


async def test_pod_a_happy_path(monkeypatch, inmemory_runtime) -> None:
    candidate = make_candidate("owner/repo")
    verdict = make_triage_verdict()
    debate = make_debate_outcome("owner/repo")

    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=[candidate]))
    monkeypatch.setattr("agency.pods.pod_a.main.triage_candidate", AsyncMock(return_value=verdict))
    monkeypatch.setattr("agency.pods.pod_a.main.run_debate", AsyncMock(return_value=debate))

    result = await _invoke_pod_a(_make_task())
    pod_output = result["pod_output"]

    assert pod_output.artifact_type == "report"
    assert pod_output.pod == "A"
    assert pod_output.irreversible_action_proposed is False
    # Transcript ID must be a non-empty UUID string.
    assert len(pod_output.debate_transcript_id) > 0
    # Supervisor stub sees irreversible=False → APPROVE → execute_action → error=None.
    assert result.get("error") is None

    artifact = pod_output.artifact
    assert artifact["truncated"] is False
    assert "owner/repo" in artifact["top_candidates"]


# ---------------------------------------------------------------------------
# Budget exhaustion
# ---------------------------------------------------------------------------


async def test_pod_a_budget_exhaustion_returns_partial(monkeypatch, inmemory_runtime) -> None:
    """TaskBudget too small for any debate → truncated artifact, no exception."""
    candidates = [make_candidate(f"owner/repo-{i}") for i in range(3)]
    verdicts = [make_triage_verdict() for _ in candidates]

    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=candidates))

    call_count = 0

    async def mock_triage(c, llm):
        nonlocal call_count
        call_count += 1
        return verdicts[call_count - 1]

    monkeypatch.setattr("agency.pods.pod_a.main.triage_candidate", mock_triage)
    # run_debate should never be called — budget check before it fires.
    run_debate_mock = AsyncMock()
    monkeypatch.setattr("agency.pods.pod_a.main.run_debate", run_debate_mock)

    # Budget too small to even clear DEBATE_RESERVE_TOKENS (80_000).
    result = await _invoke_pod_a(_make_task(daily_token_budget=5_000))
    pod_output = result["pod_output"]

    artifact = pod_output.artifact
    assert artifact["truncated"] is True
    assert "budget" in str(artifact["note"]).lower()
    run_debate_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


async def test_pod_a_timeout_returns_partial(monkeypatch, inmemory_runtime) -> None:
    """Zero-second timeout fires on first await → truncated artifact."""
    import agency.pods.pod_a.main as main_mod

    monkeypatch.setattr(main_mod, "_POD_A_TIMEOUT", 0)

    # scout_candidates will be the first await inside the timeout block.
    monkeypatch.setattr(
        "agency.pods.pod_a.main.scout_candidates",
        AsyncMock(return_value=[make_candidate()]),
    )
    # triage_candidate and run_debate should be unreachable or also time out.
    monkeypatch.setattr("agency.pods.pod_a.main.triage_candidate", AsyncMock(return_value=make_triage_verdict()))
    monkeypatch.setattr("agency.pods.pod_a.main.run_debate", AsyncMock(return_value=make_debate_outcome()))

    result = await _invoke_pod_a(_make_task())
    pod_output = result["pod_output"]

    artifact = pod_output.artifact
    assert artifact["truncated"] is True
    assert "TaskTimedOut" in str(artifact["note"])


# ---------------------------------------------------------------------------
# Supervisor wiring
# ---------------------------------------------------------------------------


async def test_pod_a_supervisor_approves_pod_a_output(monkeypatch, inmemory_runtime) -> None:
    """Pod A output (irreversible=False) → supervisor APPROVE → execute_action → error=None."""
    candidate = make_candidate()
    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=[candidate]))
    monkeypatch.setattr("agency.pods.pod_a.main.triage_candidate", AsyncMock(return_value=make_triage_verdict()))
    monkeypatch.setattr("agency.pods.pod_a.main.run_debate", AsyncMock(return_value=make_debate_outcome()))

    result = await _invoke_pod_a(_make_task())

    assert result.get("error") is None
    supervisor_verdict = result.get("pending_supervisor_verdict")
    assert supervisor_verdict is not None
    assert supervisor_verdict.decision == "APPROVE"


# ---------------------------------------------------------------------------
# Token consumption guardrail
# ---------------------------------------------------------------------------


async def test_pod_a_token_consumption_under_guardrail(monkeypatch, inmemory_runtime) -> None:
    """5 candidates × stub debates should consume far fewer than 500K tokens."""
    candidates = [make_candidate(f"owner/repo-{i}") for i in range(5)]
    verdicts = [make_triage_verdict() for _ in candidates]
    debates = [make_debate_outcome(f"owner/repo-{i}") for i in range(5)]

    call_index = 0

    async def mock_triage(c, llm):
        nonlocal call_index
        v = verdicts[call_index % len(verdicts)]
        call_index += 1
        return v

    debate_index = 0

    async def mock_debate(c, t, lw, ld, *, task_id=None):
        nonlocal debate_index
        d = debates[debate_index % len(debates)]
        debate_index += 1
        return d

    monkeypatch.setattr("agency.pods.pod_a.main.scout_candidates", AsyncMock(return_value=candidates))
    monkeypatch.setattr("agency.pods.pod_a.main.triage_candidate", mock_triage)
    monkeypatch.setattr("agency.pods.pod_a.main.run_debate", mock_debate)

    result = await _invoke_pod_a(_make_task(daily_token_budget=500_000))
    pod_output = result["pod_output"]

    # Stub debates report 30 tokens each × 5 = 150 tokens total.
    # Well under 500K.
    assert pod_output.tokens_consumed < 500_000, (
        f"Token consumption {pod_output.tokens_consumed} exceeds 500K guardrail"
    )
