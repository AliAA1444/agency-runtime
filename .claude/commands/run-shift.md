---
name: run-shift
description: Start a single shift simulation locally for testing. Instantiates all 4 Pods, runs them through the debate protocol against fixture tasks, and prints a per-Pod cost and decision summary. Does not push any output to external systems.
argument-hint: "[--pod=A|B|C|D] [--dry-run] [--fixtures=PATH]"
---

## /run-shift

Starts a local shift simulation for the agency-runtime system. Use this to test the full Pod → Supervisor flow against fixture tasks without consuming production API budget.

## What it does

1. Loads fixture tasks from `./fixtures/shift_tasks.json` (or the path specified by `--fixtures`).
2. Initializes all 4 Pods (A: OSS Scout, B: Security Auditor, C: Active Executor, D: Strategic Incubator).
3. Runs each Pod through its appropriate protocol:
   - Pods A, B, D: full debate protocol (Innovator → Critic → Director, up to 3 rounds).
   - Pod C: direct Code Writer → Supervisor flow.
4. Passes each Pod output to the Supervisor for a decision (APPROVE / REJECT / ESCALATE).
5. Prints a summary table:
   - Pod | Task | Rounds | Tokens used | Supervisor decision | Wall-clock time
6. Prints total token spend and estimated cost at current model pricing.
7. Writes detailed output to `./runs/<timestamp>/`.

## Invocation

```
/run-shift
/run-shift --pod=A
/run-shift --pod=B --dry-run
/run-shift --fixtures=./fixtures/custom_tasks.json
```

Flags:
- `--pod=<A|B|C|D>`: run only the specified Pod (default: all 4).
- `--dry-run`: build the graph and validate fixtures but do not make any LLM calls. Useful for checking that the LangGraph graph compiles and all fixture files are valid.
- `--fixtures=<PATH>`: path to a JSON file containing an array of Task objects (see `.claude/context/architecture.md` for the Task schema).

## Entry point

```bash
python -m agency_runtime.cli run-shift [flags]
```

The `run-shift` command is defined in `src/agency_runtime/cli.py`. It uses the LangGraph graph defined in `src/agency_runtime/graph.py` with a local in-memory checkpointer (not the Postgres checkpointer used in production).

## Output

On completion, prints to stdout:

```
Shift simulation complete
──────────────────────────────────────────────────────────
Pod  Task ID       Rounds  Tokens    Decision    Time
A    task_abc123   2       12,450    ESCALATE    1m 23s
B    task_def456   1       8,200     APPROVE     0m 52s
C    task_ghi789   0       3,100     APPROVE     0m 31s
D    task_jkl012   3       18,900    ESCALATE    4m 07s
──────────────────────────────────────────────────────────
Total tokens:    42,650
Estimated cost:  $0.0042 (DeepSeek) + $0.0018 (Sonnet) = $0.0060
Detailed logs:   ./runs/2026-05-06T09-00-00/
```

## Notes

- The simulation uses the same agent system prompts as production (from `.claude/agents/`).
- Model calls are real (not mocked) unless `--dry-run` is specified. Costs apply.
- The Postgres checkpointer is NOT used in simulation mode. State is in-memory only.
- ESCALATE decisions do not trigger the human gate in simulation mode — they are logged as ESCALATE and the simulation continues.
