# agency-runtime

A multi-agent runtime built on LangGraph. Agent "pods" work on research tasks,
a supervisor checks every result, and any irreversible action (such as opening
a pull request) waits for a human to approve it. Token use is capped at several
levels.

This repository is at the **v0.2.0 hardening commit** (May 2026; `pyproject.toml`
still says 0.1.0). It is a personal project.

## The problem

LLM agents that can act, for example by opening pull requests, need hard
limits. They can loop, overspend, return malformed output, or take an action
nobody approved. Rules in a prompt are not enough, so the limits here are
enforced in code.

## How it works

The whole system is one LangGraph `StateGraph`:

```mermaid
flowchart LR
    T["Task"] --> R["Router"]
    R --> A["Pod A<br/>open-source scout"]
    R --> B["Pod B<br/>security auditor"]
    R --> CD["Pods C, D<br/>(stubs)"]
    A --> S["Supervisor<br/>4 checks"]
    B --> S
    CD --> S
    S -->|APPROVE| X["Execute action"]
    S -->|REJECT| L["Log rejection"]
    S -->|ESCALATE| H["Human gate<br/>interrupt()"]
    H -->|approved| X
    H -->|rejected| L
    P[("Postgres<br/>checkpoints")] -.-> H
```

- **Pod A (open-source scout):** finds and scores GitHub repositories, then
  runs a debate: an Innovator proposes, a Critic challenges, and a Director
  writes the result.
- **Pod B (security auditor):** runs static analysis on a repository, triages
  the findings, debates a patch, and proposes a fix that can be opened as a
  pull request.
- **Pods C and D** are stubs in this version.
- **Supervisor:** every pod output goes through four checks:
  1. JSON mode at the model provider.
  2. Pydantic validation, with one retry.
  3. Simple checks on the reasoning text (too short, chatbot-style openers,
     code or JSON instead of prose).
  4. Any output that proposes an irreversible action is forced to ESCALATE,
     even if the model said APPROVE.

  A validation failure or a budget error also escalates.
- **Human gate:** uses LangGraph's `interrupt()`. State is checkpointed in
  Postgres, so a paused run survives a process restart and resumes with the
  human's decision.
- **Circuit breakers:** a token cap per model call, token budgets per task and
  per shift, a graph recursion limit of 25, and wall-clock timeouts.
- **Transcripts:** kept for a set number of days, then rotated, with a CLI
  command to run the rotation.

Full design notes: [AGENCY_ARCHITECTURE.md](AGENCY_ARCHITECTURE.md).

## Stack

- Python 3.12, managed with uv
- LangGraph with the Postgres checkpointer
- Pydantic and pydantic-settings
- OpenAI Python client against an OpenAI-compatible LLM API
- asyncpg / psycopg, httpx, tenacity, structlog
- pytest, ruff, mypy

## How to run

```bash
uv sync --extra dev
uv run pytest
```

Settings are read from environment variables or a `.env` file (git-ignored):
`MOONSHOT_API_KEY`, `POSTGRES_URL`, `GITHUB_TOKEN`, and `DEV_MODE`. `DEV_MODE`
turns on a test hook and must not be set outside tests.

The graph is used from Python: `build_agency_graph()` and
`default_invoke_config(thread_id)` in `agency.graph`, and
`resume_with_human_decision()` in `agency.supervisor.resume`. The CLI has one
command: `uv run agency rotate-transcripts`.

## Results

- 169 tests pass; 3 Postgres tests are skipped because they need Docker and
  `testcontainers`, which is not in the lock file. The tests mock all model and
  GitHub calls, so no API keys are needed.
- mypy reports no issues in 41 source files.

## Roadmap

- Implement Pod C (code changes in a sandbox) and Pod D (long-term planning).
- Rework Pod B into an engineering-synthesis pod (in progress, not in this
  version).
- A dashboard panel for the human approval step.
- Add `testcontainers` to the lock file so the Postgres tests run by default.
