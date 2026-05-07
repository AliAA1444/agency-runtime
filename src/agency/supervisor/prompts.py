"""Load and parse .claude/agents/supervisor.md at module import time.

Produces one cached system prompt per Pod (A/B/C/D). Each prompt is:
  [global preamble + output format rules]
  + [the specific Pod's decision rules]
  + [untrusted-input / prompt-injection protocol]

Caching is intentional: the file is small and the parsing is cheap;
avoiding repeated disk I/O during a shift is the right trade-off.
"""
from __future__ import annotations

import re
from pathlib import Path

from agency.state import PodId

_SUPERVISOR_MD = Path(__file__).parents[3] / ".claude" / "agents" / "supervisor.md"

_FRONTMATTER_RE = re.compile(r"^---\n.*?^---\n", re.DOTALL | re.MULTILINE)
_POD_HEADER_RE = re.compile(r"^### Pod [ABCD]", re.MULTILINE)
_SECTION_HEADER_RE = re.compile(r"^## ", re.MULTILINE)


def _load_supervisor_md() -> str:
    text = _SUPERVISOR_MD.read_text(encoding="utf-8")
    return _FRONTMATTER_RE.sub("", text, count=1).strip()


def _parse_prompts(body: str) -> dict[PodId, str]:
    """Split body into per-Pod system prompts."""
    # Find the "## Per-Pod decision rules" section boundary
    per_pod_match = re.search(r"^## Per-Pod decision rules\s*$", body, re.MULTILINE)
    untrusted_match = re.search(r"^## Untrusted input protocol", body, re.MULTILINE)

    if per_pod_match is None:
        raise ValueError("Could not find '## Per-Pod decision rules' in supervisor.md")
    if untrusted_match is None:
        raise ValueError("Could not find '## Untrusted input protocol' in supervisor.md")

    preamble = body[: per_pod_match.start()].rstrip()
    pod_block = body[per_pod_match.start() : untrusted_match.start()]
    footer = body[untrusted_match.start() :].rstrip()

    # Split pod_block into per-pod subsections
    pod_positions: list[tuple[str, int]] = []
    for m in _POD_HEADER_RE.finditer(pod_block):
        pod_letter = m.group(0)[-1]  # e.g. "A"
        pod_positions.append((pod_letter, m.start()))

    raw: dict[str, str] = {}
    for i, (letter, start) in enumerate(pod_positions):
        end = pod_positions[i + 1][1] if i + 1 < len(pod_positions) else len(pod_block)
        pod_section = pod_block[start:end].rstrip()
        # Compose: preamble + blank + the single pod rule section + blank + footer
        full_prompt = (
            preamble
            + "\n\n## Per-Pod decision rules\n\n"
            + pod_section
            + "\n\n"
            + footer
        )
        raw[letter] = full_prompt

    missing = set("ABCD") - set(raw.keys())
    if missing:
        raise ValueError(f"supervisor.md missing Pod sections: {missing}")

    return {k: raw[k] for k in ("A", "B", "C", "D")}  # type: ignore[misc]


_body = _load_supervisor_md()
_PROMPTS: dict[PodId, str] = _parse_prompts(_body)


def supervisor_prompt_for(pod: PodId) -> str:
    """Return the supervisor system prompt with only the given Pod's rules included."""
    return _PROMPTS[pod]
