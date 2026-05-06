# Debate Protocol

Applies to: Pods A, B, D. Pod C uses a direct Innovator → Supervisor flow (no debate).

## Overview

The debate protocol is a structured multi-round process in which an Innovator generates proposals and a Critic attacks them. A Director synthesizes the full transcript into a final artifact. The goal is convergence on a defensible output, not exhaustion of rounds.

## Round structure

Maximum 3 rounds. Convergence-based early exit after each round.

```
Round 1 (mandatory)
  ├── Innovator: generates 1–3 Proposals  [independent — no Critic visibility]
  └── Critic: generates Attacks on task context  [independent — no Proposal visibility]

Round 2 (mandatory if Round 1 did not converge)
  ├── Innovator: reads Critic attacks, produces rebuttals or revised Proposals
  └── Critic: reads Innovator Proposals from Round 1, produces targeted Attacks

Round 3 (conditional — see exit criteria)
  ├── Innovator: final rebuttals
  └── Critic: final attacks (restricted to unresolved severity≥medium issues only)

Director synthesis (after whichever round ends the debate)
  └── Director: reads full transcript, produces final artifact or DEFER
```

## Round 1: independent generation

Innovator and Critic run in parallel with no cross-visibility:
- Innovator receives: `pod_context`, `task_description`
- Critic receives: `pod_context`, `task_description` (no proposals)

In Round 1, the Critic produces attacks on the task-level approach, not on specific proposals (since it has not seen them). This seeds the Critic's perspective independently before proposals are shared.

## Round 2: cross-attack and rebuttal

Both agents now see each other's Round 1 output:
- Innovator receives: its Round 1 proposals + all Round 1 Critic attacks → produces rebuttals or revised proposals
- Critic receives: all Round 1 Innovator proposals + its own Round 1 attacks → produces targeted attacks on specific proposals (must reference `target_proposal_id`)

## Round 3: conditional

Round 3 runs only if BOTH of the following are true after Round 2:
1. Convergence has not been detected (see below).
2. At least one `fatal`-severity attack from Round 2 remains without a rebuttal.

If only medium/low attacks are unresolved, skip Round 3 and proceed to Director synthesis. The Director will surface unresolved items as `unresolved_disagreements`.

Round 3 is abbreviated:
- Critic: restricted to unresolved `severity >= medium` attacks only. No new attack categories.
- Innovator: final rebuttals only. No new proposals.

## Convergence detection

After each round (evaluated by the orchestrator, not the agents):

**Converged** if: the Critic's output for that round contains zero new `severity >= medium` attacks that were not already present in the previous round.

When convergence is detected, proceed immediately to Director synthesis without running further rounds.

A `severity = low` attack does not block convergence. A `fatal` attack that is rebutted in the same round does not block convergence (but the Director will note whether the rebuttal was credible).

## Director synthesis

After the final round (whether Round 1, 2, or 3):
1. Director receives the complete transcript: all rounds, all proposals, all attacks, all rebuttals, plus convergence metadata.
2. Director produces the final artifact (schema in `.claude/agents/director.md`) or `DEFER`.
3. DEFER triggers automatic ESCALATE to the Supervisor, which passes it to the human gate.

## Orchestrator responsibilities

The orchestrator (LangGraph graph) is responsible for:
- Enforcing the 3-round maximum.
- Evaluating convergence after each round using the rule above.
- Injecting appropriate context into each agent call (controlling cross-visibility).
- Tracking `tokens_used` across the full debate for circuit breaker Layer 2.
- Enforcing wall-clock timeouts per Pod (see `.claude/workflows/circuit-breakers.md`).

Agents do not self-terminate or self-evaluate convergence. They respond to what they are given.

## Token budget guidance

A typical 2-round debate consumes approximately:
- Round 1: ~3,000 tokens (Innovator ~1,500 + Critic ~1,500)
- Round 2: ~4,000 tokens (cross-context is larger)
- Director synthesis: ~5,000–8,000 tokens (reads full transcript)

Total: ~12,000–15,000 tokens for a 2-round debate, well within the 50K per-task budget. A 3-round debate adds ~3,000–4,000 tokens and still fits comfortably.
