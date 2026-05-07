"""Tests for Pod A triage (one-LLM-call per candidate scoring)."""
from __future__ import annotations

import pytest

from agency.pods.pod_a.triage import (
    DROP_THRESHOLD,
    _enforce_drop_threshold,
    composite_score,
    triage_candidate,
)
from agency.state import TriageVerdict
from tests.pods.conftest import StubLLM, make_candidate, make_triage_verdict

# ---------------------------------------------------------------------------
# _enforce_drop_threshold
# ---------------------------------------------------------------------------


def test_enforce_drop_threshold_preserves_existing_kill_reason() -> None:
    verdict = make_triage_verdict(
        commercial_potential=1,
        kill_reason="already killed",
    )
    result = _enforce_drop_threshold(verdict)
    assert result.kill_reason == "already killed"


@pytest.mark.parametrize(
    "cp,iq,ma",
    [
        (DROP_THRESHOLD, 4, 4),
        (4, DROP_THRESHOLD, 4),
        (4, 4, DROP_THRESHOLD),
        (1, 1, 1),
    ],
)
def test_enforce_drop_threshold_sets_kill_reason_when_low(
    cp: int, iq: int, ma: int
) -> None:
    verdict = make_triage_verdict(
        commercial_potential=cp,
        implementation_quality=iq,
        market_adjacency=ma,
    )
    result = _enforce_drop_threshold(verdict)
    assert result.kill_reason is not None
    assert str(DROP_THRESHOLD) in result.kill_reason


def test_enforce_drop_threshold_no_kill_when_above_threshold() -> None:
    verdict = make_triage_verdict(
        commercial_potential=DROP_THRESHOLD + 1,
        implementation_quality=DROP_THRESHOLD + 1,
        market_adjacency=DROP_THRESHOLD + 1,
    )
    result = _enforce_drop_threshold(verdict)
    assert result.kill_reason is None


# ---------------------------------------------------------------------------
# composite_score
# ---------------------------------------------------------------------------


def test_composite_score_weights() -> None:
    verdict = make_triage_verdict(commercial_potential=5, implementation_quality=1, market_adjacency=5)
    expected = 0.4 * 5 + 0.2 * 1 + 0.4 * 5
    assert composite_score(verdict) == pytest.approx(expected)


def test_composite_score_all_equal() -> None:
    verdict = make_triage_verdict(commercial_potential=3, implementation_quality=3, market_adjacency=3)
    assert composite_score(verdict) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# triage_candidate
# ---------------------------------------------------------------------------


async def test_triage_candidate_returns_verdict_when_healthy() -> None:
    verdict = make_triage_verdict()
    llm = StubLLM([verdict])
    result = await triage_candidate(make_candidate(), llm)  # type: ignore[arg-type]
    assert result.kill_reason is None
    assert result.commercial_potential == 4


async def test_triage_candidate_enforces_drop_threshold() -> None:
    low_verdict = TriageVerdict(
        commercial_potential=DROP_THRESHOLD,
        implementation_quality=4,
        market_adjacency=4,
        primary_concept="low commercial",
        kill_reason=None,
    )
    llm = StubLLM([low_verdict])
    result = await triage_candidate(make_candidate(), llm)  # type: ignore[arg-type]
    assert result.kill_reason is not None


async def test_triage_candidate_preserves_llm_kill_reason() -> None:
    verdict = TriageVerdict(
        commercial_potential=3,
        implementation_quality=3,
        market_adjacency=3,
        primary_concept="test",
        kill_reason="single vendor dependency",
    )
    llm = StubLLM([verdict])
    result = await triage_candidate(make_candidate(), llm)  # type: ignore[arg-type]
    assert result.kill_reason == "single vendor dependency"
