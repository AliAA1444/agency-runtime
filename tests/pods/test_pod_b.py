"""End-to-end Pod B node tests through the real LangGraph graph."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import agency.pods.pod_b.runtime as _runtime_b
from agency.circuit_breakers import InMemoryShiftBudget
from agency.graph import build_agency_graph, default_invoke_config
from agency.pods.pod_b.transcripts import InMemoryTranscriptStore
from agency.state import (
    ChangedFile,
    Finding,
    PatchProposal,
    Task,
    TestPlan,
    TriagedFinding,
)

_COMFORTABLE_BUDGET = 500_000


def _make_task(
    target_repo: str = "owner/repo",
    daily_token_budget: int = _COMFORTABLE_BUDGET,
    force_decision: str = "APPROVE",
) -> Task:
    # force_decision avoids real LLM calls in pod-level tests.
    # Supervisor decision quality is tested separately in test_supervisor.py.
    return Task(
        task_id="t1",
        pod="B",
        payload={"target_repo": target_repo, "force_decision": force_decision},
        priority=5,
        daily_token_budget=daily_token_budget,
    )


def _make_changed_file(path: str = "src/app.py") -> ChangedFile:
    return ChangedFile(
        path=path,
        language="python",
        diff_hunks=["@@ -10,3 +10,5 @@\n+user_id = request.get('id')"],
        full_content_excerpt="cursor.execute(f'SELECT * FROM users WHERE id={user_id}')",
        changed_line_ranges=[(10, 12)],
    )


def _make_finding(path: str = "src/app.py") -> Finding:
    return Finding(
        rule_id="python.sql-injection",
        tool="semgrep",
        severity="critical",
        file_path=path,
        line_start=10,
        line_end=10,
        message="SQL injection",
        code_snippet="cursor.execute(f'...')",
        fingerprint="a" * 64,
    )


def _make_triaged(path: str = "src/app.py") -> TriagedFinding:
    return TriagedFinding(
        finding=_make_finding(path),
        classification="critical",
        reasoning="Exploitable",
        confidence=0.95,
    )


def _make_patch(task_id: str = "t1") -> PatchProposal:
    return PatchProposal(
        task_id=task_id,
        target_file="src/app.py",
        vulnerability_class="SQL injection",
        patch_description="Use parameterized queries",
        diff_text="--- a\n+++ b\n-cursor.execute(f'...')\n+cursor.execute('...', (uid,))",
        test_plan=TestPlan(
            unit_tests=["test_params"],
            integration_tests=[],
            manual_verification_steps=[],
        ),
        files_modified=["src/app.py"],
        introduces_dependencies=False,
        risk_assessment="high",
        high_signal_agreements=[],
        unresolved_disagreements=[],
        supervisor_recommended_action="ESCALATE",
    )


@pytest.fixture
def inmemory_runtime_b():
    prev_sb = _runtime_b._shift_budget
    prev_ts = _runtime_b._transcript_store
    _runtime_b.set_shift_budget(InMemoryShiftBudget(10_000_000))
    _runtime_b.set_transcript_store(InMemoryTranscriptStore())
    yield
    _runtime_b._shift_budget = prev_sb
    _runtime_b._transcript_store = prev_ts


async def _invoke_pod_b(task: Task) -> dict:
    graph = build_agency_graph(InMemorySaver())
    cfg = default_invoke_config("test-pod-b-1")
    return await graph.ainvoke({"task": task}, cfg)


# ---------------------------------------------------------------------------
# Happy path: patch proposed → ESCALATE → human_gate interrupt
# ---------------------------------------------------------------------------


async def test_pod_b_with_patch_escalates_to_human_gate(
    monkeypatch, inmemory_runtime_b, inmemory_runtime
) -> None:
    """1 critical finding → patch proposed → irreversible=True → human_gate."""
    changed_file = _make_changed_file()
    triaged = _make_triaged()
    patch = _make_patch()

    monkeypatch.setattr(
        "agency.pods.pod_b.main.fetch_recent_diffs",
        AsyncMock(return_value=[changed_file]),
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.run_static_analyzers",
        AsyncMock(return_value=[triaged.finding]),
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.triage_findings",
        AsyncMock(return_value=[triaged]),
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.run_debate",
        AsyncMock(
            return_value=type(
                "DebateOutcome",
                (),
                {
                    "converged": True,
                    "deferred": False,
                    "artifact": patch,
                    "tokens_consumed": 100,
                    "rounds": [],
                    "fatal_unresolved": False,
                    "note": None,
                    "candidate_full_name": "src/app.py::python.sql-injection",
                    "model_dump": lambda self, **kw: {},
                },
            )()
        ),
    )

    monkeypatch.setattr(
        "agency.supervisor.human_gate.persist_pending_approval", AsyncMock()
    )
    graph = build_agency_graph(InMemorySaver())
    cfg = default_invoke_config("test-pod-b-escalate")
    await graph.ainvoke({"task": _make_task(force_decision="ESCALATE")}, cfg)

    snap = await graph.aget_state(cfg)
    # Supervisor ESCALATEs → human_gate interrupt
    assert snap.next == ("human_gate",)


# ---------------------------------------------------------------------------
# No findings → no patches → APPROVE
# ---------------------------------------------------------------------------


async def test_pod_b_no_findings_approves(monkeypatch, inmemory_runtime_b, inmemory_runtime) -> None:
    monkeypatch.setattr(
        "agency.pods.pod_b.main.fetch_recent_diffs",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.run_static_analyzers",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.triage_findings",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr("agency.pods.pod_b.main.run_debate", AsyncMock())

    result = await _invoke_pod_b(_make_task())
    pod_output = result["pod_output"]

    assert pod_output.irreversible_action_proposed is False
    assert pod_output.artifact["patch_count"] == 0
    assert result.get("error") is None


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


async def test_pod_b_timeout_returns_partial(monkeypatch, inmemory_runtime_b, inmemory_runtime) -> None:
    """TaskTimedOut raised during fetch → truncated artifact, no exception."""
    from agency.exceptions import TaskTimedOut

    monkeypatch.setattr(
        "agency.pods.pod_b.main.fetch_recent_diffs",
        AsyncMock(side_effect=TaskTimedOut("task exceeded 0s wall-clock limit")),
    )

    result = await _invoke_pod_b(_make_task())
    pod_output = result["pod_output"]

    assert pod_output.artifact["truncated"] is True
    assert "TaskTimedOut" in str(pod_output.artifact["note"])


# ---------------------------------------------------------------------------
# Network failure → truncated artifact, no exception
# ---------------------------------------------------------------------------


async def test_pod_b_network_error_truncates(monkeypatch, inmemory_runtime_b, inmemory_runtime) -> None:
    import httpx

    monkeypatch.setattr(
        "agency.pods.pod_b.main.fetch_recent_diffs",
        AsyncMock(side_effect=httpx.NetworkError("connection refused")),
    )

    result = await _invoke_pod_b(_make_task())
    pod_output = result["pod_output"]

    assert pod_output.artifact["truncated"] is True
    assert "NetworkError" in str(pod_output.artifact["note"])


# ---------------------------------------------------------------------------
# Token guardrail
# ---------------------------------------------------------------------------


async def test_pod_b_token_consumption_under_guardrail(
    monkeypatch, inmemory_runtime_b, inmemory_runtime
) -> None:
    changed_files = [_make_changed_file(f"src/file{i}.py") for i in range(3)]
    triaged_findings = [_make_triaged(f"src/file{i}.py") for i in range(3)]
    raw_findings = [t.finding for t in triaged_findings]

    monkeypatch.setattr(
        "agency.pods.pod_b.main.fetch_recent_diffs",
        AsyncMock(return_value=changed_files),
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.run_static_analyzers",
        AsyncMock(return_value=raw_findings),
    )
    monkeypatch.setattr(
        "agency.pods.pod_b.main.triage_findings",
        AsyncMock(return_value=triaged_findings),
    )

    call_idx = 0

    async def _mock_debate(triaged, file, lw, ld, **kwargs):
        nonlocal call_idx
        from agency.state import DebateOutcome

        outcome = DebateOutcome(
            candidate_full_name=f"n{call_idx}",
            rounds=[],
            converged=True,
            fatal_unresolved=False,
            artifact=None,
            deferred=True,
            tokens_consumed=50,
        )
        call_idx += 1
        return outcome

    monkeypatch.setattr("agency.pods.pod_b.main.run_debate", _mock_debate)

    result = await _invoke_pod_b(_make_task(daily_token_budget=500_000))
    pod_output = result["pod_output"]

    assert pod_output.tokens_consumed < 500_000
