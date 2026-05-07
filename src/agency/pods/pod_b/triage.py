"""LLM-based security finding triage for Pod B.

Classifies findings in batches of ≤5 per LLM call. Drops false_positive and
low_severity findings. On schema failure for a batch, logs and drops that
batch only.
"""
from __future__ import annotations

import json
import logging
from typing import cast

from pydantic import BaseModel

from agency.exceptions import SchemaValidationFailure
from agency.llm import TokenCountedLLM
from agency.state import Finding, TriagedFinding

log = logging.getLogger(__name__)

TRIAGE_BATCH_SIZE = 5
TRIAGE_MAX_INPUT = 1500
TRIAGE_MAX_OUTPUT = 600

_TRIAGE_SYSTEM_PROMPT = """\
You are a security triage assistant for a software research agency. You will
receive a batch of static-analysis findings and must classify each one.

For each finding output a JSON object with these fields:
  - finding: the original finding object (pass through unchanged)
  - classification: one of "false_positive", "low_severity", "requires_review", "critical"
  - reasoning: a short explanation (≤120 chars)
  - confidence: float 0.0–1.0

Classification guide:
  false_positive  – The tool flagged something that is clearly safe in context.
  low_severity    – A real but inconsequential issue; no immediate risk.
  requires_review – Real security concern that needs a patch proposal.
  critical        – Exploitable vulnerability; treat with the highest urgency.

Output FORMAT: a JSON object {"classifications": [...]} with one entry per input finding.
Preserve the exact "finding" field from input — do not alter it.
"""


class _TriageBatchResult(BaseModel):
    classifications: list[TriagedFinding]


def _serialize_findings(findings: list[Finding]) -> str:
    return json.dumps([f.model_dump(mode="json") for f in findings], indent=2)


async def triage_findings(
    findings: list[Finding],
    llm: TokenCountedLLM,
) -> list[TriagedFinding]:
    """Triage `findings` in batches of ≤TRIAGE_BATCH_SIZE.

    Returns only requires_review and critical findings.
    """
    if not findings:
        return []

    results: list[TriagedFinding] = []
    for i in range(0, len(findings), TRIAGE_BATCH_SIZE):
        batch = findings[i : i + TRIAGE_BATCH_SIZE]
        user = _serialize_findings(batch)
        try:
            output, _ = await llm.complete(
                system=_TRIAGE_SYSTEM_PROMPT,
                user=user,
                schema=_TriageBatchResult,
                max_input_tokens=TRIAGE_MAX_INPUT,
                max_output_tokens=TRIAGE_MAX_OUTPUT,
            )
            batch_result = cast(_TriageBatchResult, output)
            for t in batch_result.classifications:
                if t.classification in ("requires_review", "critical"):
                    results.append(t)
        except SchemaValidationFailure as e:
            log.warning("triage batch %d failed schema validation: %s — dropping batch", i, e)
        except Exception as e:
            log.warning("triage batch %d failed: %s — dropping batch", i, e)

    return results
