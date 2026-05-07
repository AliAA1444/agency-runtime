"""Cheap sanity heuristics for Supervisor reasoning strings.

These run after Pydantic validation (Layer 2) and before Layer-4 override.
Any positive hit forces an ESCALATE regardless of the LLM's stated decision.
"""
from __future__ import annotations

_CONVERSATIONAL_OPENERS: tuple[str, ...] = (
    "i ", "as an ai", "sure,", "sure!", "sure ", "here", "okay"
)


def is_suspect_reasoning(text: str) -> tuple[bool, str | None]:
    """Return (is_suspect, reason). Cheap heuristics, no I/O."""
    if len(text.strip()) < 10:
        return True, "reasoning too short"
    lowered = text.lower().strip()
    if lowered.startswith(_CONVERSATIONAL_OPENERS):
        return True, "conversational opener"
    if "json" in lowered or "```" in text or "{" in text:
        return True, "contains structural artifacts"
    return False, None
