"""Tests for Pod B LLM triage."""
from __future__ import annotations

from agency.exceptions import SchemaValidationFailure
from agency.pods.pod_b.triage import _TriageBatchResult, triage_findings
from agency.state import Finding, TriagedFinding
from tests.pods.conftest import StubLLM


def _make_finding(n: int = 0) -> Finding:
    return Finding(
        rule_id=f"test.rule.{n}",
        tool="semgrep",
        severity="high",
        file_path=f"src/file{n}.py",
        line_start=n + 1,
        line_end=n + 1,
        message="Test finding",
        code_snippet="bad_code()",
        fingerprint=f"fp{n:040d}",
    )


def _make_triaged(finding: Finding, cls: str = "requires_review") -> TriagedFinding:
    return TriagedFinding(
        finding=finding,
        classification=cls,  # type: ignore[arg-type]
        reasoning="test reasoning",
        confidence=0.9,
    )


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


async def test_triage_12_findings_uses_3_llm_calls() -> None:
    findings = [_make_finding(i) for i in range(12)]
    # Prepare 3 batch responses (5,5,2)
    responses = [
        _TriageBatchResult(
            classifications=[_make_triaged(f) for f in findings[0:5]]
        ),
        _TriageBatchResult(
            classifications=[_make_triaged(f) for f in findings[5:10]]
        ),
        _TriageBatchResult(
            classifications=[_make_triaged(f) for f in findings[10:12]]
        ),
    ]
    llm = StubLLM(responses)
    result = await triage_findings(findings, llm)  # type: ignore[arg-type]
    assert len(result) == 12
    # All 3 batches consumed
    assert len(llm._queue) == 0


async def test_triage_filters_fp_and_low_severity() -> None:
    findings = [_make_finding(0), _make_finding(1), _make_finding(2)]
    response = _TriageBatchResult(
        classifications=[
            _make_triaged(findings[0], "false_positive"),
            _make_triaged(findings[1], "low_severity"),
            _make_triaged(findings[2], "critical"),
        ]
    )
    llm = StubLLM([response])
    result = await triage_findings(findings, llm)  # type: ignore[arg-type]
    assert len(result) == 1
    assert result[0].classification == "critical"


async def test_triage_empty_input_returns_empty() -> None:
    llm = StubLLM([])
    result = await triage_findings([], llm)  # type: ignore[arg-type]
    assert result == []
    assert len(llm._queue) == 0


async def test_triage_schema_failure_drops_batch_continues_others() -> None:
    findings = [_make_finding(i) for i in range(8)]
    response_ok = _TriageBatchResult(
        classifications=[_make_triaged(f, "requires_review") for f in findings[5:8]]
    )
    llm = StubLLM([SchemaValidationFailure("bad json"), response_ok])
    result = await triage_findings(findings, llm)  # type: ignore[arg-type]
    # First batch (0-4) dropped; second batch (5-7) succeeds
    assert len(result) == 3
    assert all(r.classification == "requires_review" for r in result)
