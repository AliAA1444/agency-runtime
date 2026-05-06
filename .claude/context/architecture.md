# Architecture Reference

Shared reference for all agents. Read-only. Do not modify during a shift.

## System diagram

```
                        ┌─────────────────┐
                        │   Human Gate    │
                        │  (approval UI)  │
                        └────────▲────────┘
                                 │ ESCALATE
                        ┌────────┴────────┐
                        │   Supervisor    │
                        │ (Sonnet 4.6)    │
                        │ APPROVE/REJECT/ │
                        │ ESCALATE        │
                        └────────▲────────┘
                                 │ Pod output
          ┌──────────────────────┼──────────────────────┐
          │                      │                      │
   ┌──────┴──────┐       ┌───────┴───────┐     ┌───────┴───────┐
   │   Pod A     │       │    Pod B      │     │    Pod C      │
   │  OSS Scout  │       │  Sec Auditor  │     │   Executor    │
   │             │       │               │     │               │
   │ Innovator   │       │  Innovator    │     │  Code Writer  │
   │ + Critic    │       │  + Critic     │     │  (no debate)  │
   │ → Director  │       │  → Director   │     │               │
   └─────────────┘       └───────────────┘     └───────────────┘
          │                                            │
          │              ┌───────────────┐            │
          └──────────────┤    Pod D      ├────────────┘
                         │  Incubator    │
                         │               │
                         │  Innovator    │
                         │  + Critic     │
                         │  → Director   │
                         └───────────────┘

Model legend:
  Innovator, Critic, Code Writer → DeepSeek V4 Flash (workhorse)
  Director, Supervisor           → Claude Sonnet 4.6 (synthesis)
```

## AgencyState TypedDict

The shared state that flows through the LangGraph graph. All Pods read from and write to this structure via the Postgres checkpointer.

```python
from typing import TypedDict, Literal

class PricingHypothesis(TypedDict):
    model: str
    unit: str
    price_usd: float
    volume_assumption: str
    gross_margin_pct: float

class Attack(TypedDict):
    target_proposal_id: str
    severity: Literal["low", "medium", "high", "fatal"]
    claim: str
    evidence: str
    falsifiable_test: str

class Proposal(TypedDict):
    proposal_id: str
    payload: dict
    reasoning: str
    confidence: float

class RoundRecord(TypedDict):
    round_number: int
    proposals: list[Proposal]
    attacks: list[Attack]
    converged: bool

class AgencyState(TypedDict):
    # Identity
    task_id: str
    pod: Literal["A", "B", "C", "D"]

    # Task input
    task_description: str
    daily_token_budget: int           # default 50_000

    # Debate state
    current_round: int                # 1-indexed; 0 before debate starts
    rounds: list[RoundRecord]         # full history
    convergence_detected: bool

    # Final outputs
    pod_output: dict | None           # Director artifact or None if not yet synthesized
    pod_output_deferred: bool         # True if Director output DEFER

    # Supervisor
    supervisor_decision: Literal["APPROVE", "REJECT", "ESCALATE"] | None
    supervisor_reasoning: str | None
    supervisor_flagged_concerns: list[str]

    # Accounting
    tokens_used: int                  # cumulative across all agent calls in this task
    wall_clock_start: float           # unix timestamp
    wall_clock_elapsed_seconds: float

    # Status
    status: Literal[
        "pending",
        "running",
        "approved",
        "rejected",
        "escalated",
        "deferred",
        "budget_exhausted",
        "timeout",
        "error",
    ]
    error_message: str | None
```

## Pod interface contract

Every Pod exposes the same LangGraph node interface:

```python
from pydantic import BaseModel
from typing import Literal

class Task(BaseModel):
    task_id: str
    pod: Literal["A", "B", "C", "D"]
    description: str
    daily_token_budget: int = 50_000

class PodOutput(BaseModel):
    task_id: str
    pod: Literal["A", "B", "C", "D"]
    artifact: dict                    # matches Director artifact schema for this Pod
    tokens_used: int
    rounds_completed: int             # 0 for Pod C (no debate)
    converged: bool                   # always True for Pod C
    deferred: bool                    # True if Director output DEFER
```

Pod C (Active Executor) skips the debate protocol. It invokes Code Writer directly and wraps the result in a PodOutput with `rounds_completed=0` and `converged=True`.

## Cost realism

Monthly budget: $20 hard ceiling. 20 working days/month assumed.

### Model pricing (approximate, verify against provider dashboard)

| Model | Input $/M tokens | Output $/M tokens |
|-------|-----------------|-------------------|
| DeepSeek V4 Flash | $0.07 | $0.28 |
| Claude Sonnet 4.6 | $3.00 | $15.00 |

### Per-shift budget allocation

| Allocation | Monthly | Per-shift (÷20) |
|------------|---------|----------------|
| DeepSeek (Pods A/B/C/D workhorses) | $15 | $0.75 |
| Claude Sonnet (Director + Supervisor) | $5 | $0.25 |
| **Total** | **$20** | **$1.00** |

### Token capacity per shift

| Model | Budget/shift | Input tokens (at input price) | Output tokens (at output price) |
|-------|-------------|------------------------------|--------------------------------|
| DeepSeek V4 Flash | $0.75 | ~10.7M input | ~2.7M output |
| Claude Sonnet 4.6 | $0.25 | ~83K input | ~16K output |

### Per-Pod rough capacity (4 Pods sharing equally)

| Pod | Model | Input tokens/shift/Pod | Tasks/shift at 50K budget |
|-----|-------|----------------------|--------------------------|
| A | DeepSeek | ~2.7M | ~53 tasks |
| B | DeepSeek | ~2.7M | ~53 tasks |
| C | DeepSeek | ~2.7M | ~53 tasks |
| D | DeepSeek | ~2.7M | ~53 tasks |
| Director (all Pods) | Sonnet | ~83K shared | ~10 Director calls/shift |
| Supervisor (all Pods) | Sonnet | (shared with Director budget) | ~10 Supervisor calls/shift |

**Key constraint**: The Sonnet budget caps the number of Director+Supervisor calls at roughly 10 combined per shift. Design Pod scheduling to stay within this. Prefer fewer, higher-quality debate runs over many shallow ones.
