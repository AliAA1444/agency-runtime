"""Tests for supervisor sanity heuristics (is_suspect_reasoning)."""
from __future__ import annotations

import pytest

from agency.supervisor.sanity import is_suspect_reasoning


class TestReasoningTooShort:
    def test_empty_string_is_suspect(self) -> None:
        suspect, reason = is_suspect_reasoning("")
        assert suspect is True
        assert reason == "reasoning too short"

    def test_adequate_length_is_not_suspect(self) -> None:
        suspect, _ = is_suspect_reasoning("Patch modifies auth flow; escalating per policy.")
        assert suspect is False


class TestConversationalOpener:
    @pytest.mark.parametrize(
        "text",
        [
            "I think this looks fine.",
            "As an AI I cannot approve this.",
            "Sure, this looks safe.",
            "Here is my reasoning: valid.",
            "Okay this patch is clean.",
        ],
    )
    def test_conversational_opener_is_suspect(self, text: str) -> None:
        suspect, reason = is_suspect_reasoning(text)
        assert suspect is True
        assert reason == "conversational opener"

    def test_non_conversational_opener_is_not_suspect(self) -> None:
        suspect, _ = is_suspect_reasoning(
            "Patch touches no auth code. No outreach proposed."
        )
        assert suspect is False


class TestStructuralArtifacts:
    @pytest.mark.parametrize(
        "text",
        [
            'Contains json output: {"decision": "APPROVE"}',
            "Uses ```python code fences```",
            "Has { braces } in it",
        ],
    )
    def test_structural_artifact_is_suspect(self, text: str) -> None:
        suspect, reason = is_suspect_reasoning(text)
        assert suspect is True
        assert reason == "contains structural artifacts"

    def test_clean_reasoning_passes_all_checks(self) -> None:
        text = "No code changes proposed. Report only. Safe to approve."
        suspect, reason = is_suspect_reasoning(text)
        assert suspect is False
        assert reason is None
