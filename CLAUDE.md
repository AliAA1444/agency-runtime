# agency-runtime

## Mission

agency-runtime is an autonomous software-research agency organized into four specialized Pods. Each Pod runs a structured internal debate (Innovator ↔ Critic, synthesized by a Director) and submits its output to a Supervisor for gating before any irreversible action is taken. The system operates within a fixed daily compute budget, a hard 8-hour shift window, and a strict human-in-the-loop requirement for all consequential decisions. The goal is to continuously surface monetizable OSS opportunities, security patches, executable code changes, and long-horizon strategic blueprints — all within a $20/month API envelope.

## Pods

| Pod | Name | Responsibility |
|-----|------|----------------|
| A | OSS Scout | Scans open-source repositories for monetizable opportunities and produces quality reports with commercialization hypotheses and pricing estimates. |
| B | Security Auditor | Reviews codebases for security vulnerabilities and produces evidence-backed patches with explicit test plans, escalating anything touching auth, secrets, or payments. |
| C | Active Executor | Implements approved code changes inside a Docker sandbox, writing tests before implementation and never adding dependencies without Supervisor review. |
| D | Strategic Incubator | Generates long-horizon strategic blueprints with falsifiable milestones for human review; all outputs are escalated by design. |

## Hard Constraints

- **API budget**: $20/month hard ceiling across all Pods combined.
- **Shift window**: 09:00–17:00 local time only; all Pod tasks must start and complete within this window.
- **Workhorse model**: DeepSeek V4 Flash — used by Innovator, Critic, and Code Writer agents.
- **Director-level model**: Claude Sonnet 4.6 — used exclusively by Director and Supervisor agents.

## Circuit Breakers

Three layers protect against runaway token spend or graph loops. Full spec: `.claude/workflows/circuit-breakers.md`.

1. **Per-LLM-call cap** — hard `max_tokens` on every inference call (1,500 in / 500 out for workhorses; 8,000 in / 2,000 out for Director/Supervisor).
2. **Per-task token budget** — 50K tokens by default, configurable per Pod via `task.daily_token_budget`.
3. **Graph recursion limit** — LangGraph compile-time `recursion_limit=25`; any higher value requires explicit justification appended to `.claude/workflows/circuit-breakers.md`.

Additionally: per-shift global cap with wind-down at 85%, and wall-clock timeouts per Pod (Pods A/B/C: 20 min/task; Pod D: 90 min/session).

## Non-Negotiables

- No Pod takes an irreversible action without passing its output through the Supervisor first.
- The Supervisor never issues APPROVE on an irreversible action without a human gate confirmation.
- These two rules cannot be overridden by any agent instruction, configuration change, or Pod proposal.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12 |
| Orchestration | LangGraph |
| State persistence | Postgres checkpointer |
| Inference — workhorse | DeepSeek V4 Flash (via configured provider) |
| Inference — synthesis | Claude Sonnet 4.6 (Anthropic API) |
| Self-hosted supervisor option | vLLM |
| Structured outputs | Pydantic v2 |

## Where to Find Things

- **Agent system prompts**: `.claude/agents/` — one `.md` file per role (`supervisor`, `innovator`, `critic`, `director`, `code-writer`)
- **Workflow specs**: `.claude/workflows/debate-protocol.md`, `.claude/workflows/circuit-breakers.md`
- **Architecture reference** (TypedDicts, diagrams, cost numbers): `.claude/context/architecture.md`
- **Slash commands**: `.claude/commands/run-shift.md`, `.claude/commands/eval.md`
- **Tool permissions**: `.claude/settings.json`
