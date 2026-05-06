# Circuit Breakers

Three independent layers protect against runaway token spend and graph loops. All three are enforced by the LangGraph orchestrator. Agents are not responsible for self-enforcing these limits.

## Layer 1: Per-LLM-call token cap

Hard `max_tokens` passed to every inference call. If a model response would exceed the limit, it is truncated. Agents must write outputs that fit within these caps — outputs truncated mid-JSON are treated as errors and the call is retried once, then the task is marked `error`.

| Agent class | max_input_tokens | max_output_tokens |
|-------------|-----------------|-------------------|
| Workhorse (Innovator, Critic, Code Writer) | 1,500 | 500 |
| Director | 8,000 | 2,000 |
| Supervisor | 8,000 | 2,000 |

These are defaults. The orchestrator may increase `max_input_tokens` for the Director/Supervisor when the debate transcript is long, up to a hard ceiling of 32,000 input tokens. Exceeding 32,000 input tokens on a single call requires explicit justification added to this file under a dated entry.

## Layer 2: Per-task token budget

Each task has a total token budget. The orchestrator tracks cumulative tokens (input + output, across all agent calls in the debate) and halts the task if the budget is reached.

| Parameter | Default | Configurable |
|-----------|---------|-------------|
| `task.daily_token_budget` | 50,000 | Yes, per Pod, per task |

When the budget is reached mid-debate, the orchestrator:
1. Does not start the next round.
2. Passes whatever transcript exists to the Director.
3. Marks the Director invocation as `budget_constrained: true`.
4. The Director may output `DEFER` if the transcript is insufficient for synthesis.

Per-Pod budget guidance (staying within $20/month, 20 working days/month):
- Pods A/B/D (DeepSeek V4 Flash at ~$0.07/M input, ~$0.28/M output): budget ≈ $15/month → ~$0.75/shift → ~10M DeepSeek input tokens/shift across all pods.
- Pod C (same model): smaller budgets acceptable since Code Writer calls are fewer but outputs are larger.
- Director/Supervisor (Claude Sonnet 4.6 at ~$3/M input, ~$15/M output): budget ≈ $5/month → ~$0.25/shift → ~83K Sonnet input tokens/shift across all pods.

These numbers assume the default 50K per-task budget. Raising the budget for a Pod reduces the number of tasks that can run in a shift.

## Layer 3: Graph recursion limit

LangGraph compile-time setting. Set at graph construction, not at runtime.

```python
graph = builder.compile(
    checkpointer=checkpointer,
    recursion_limit=25,   # DO NOT change without adding an entry below
)
```

**Default: 25. This is a hard policy default.**

Any value higher than 25 requires an explicit, dated justification entry in this file before the code is deployed. Raising the limit without an entry here is a policy violation.

### Justification log

*(empty — no exceptions granted yet)*

Format for new entries:
```
## Recursion limit exception — YYYY-MM-DD
Raised to: <N>
Scope: <which graph or sub-graph>
Reason: <technical justification, 1–3 sentences>
Approved by: <human reviewer>
Reverted: <date, or "pending">
```

## Per-shift global budget cap

The per-shift budget is the sum of all per-task token spends in a shift window (09:00–17:00 local).

| Threshold | Behavior |
|-----------|----------|
| 85% of shift budget consumed | Orchestrator enters wind-down mode: no new Pod tasks are started. In-flight tasks complete. |
| 100% of shift budget consumed | All in-flight tasks are halted at the next safe checkpoint (between agent calls, not mid-call). Partial outputs are discarded. |

The shift budget is derived from the $20/month API budget divided by 20 working days = $1.00/shift. The orchestrator converts this to a token count using the model mix ratio for the current shift.

## Wall-clock timeouts

Hard wall-clock timeouts enforced by the orchestrator using asyncio timeouts, not LangGraph state. A timeout is a task abort, not a graceful wind-down.

| Pod | Max time per task | On timeout |
|-----|------------------|-----------|
| A (OSS Scout) | 20 minutes | Task marked `error`, Supervisor notified, no output submitted |
| B (Security Auditor) | 20 minutes | Same |
| C (Active Executor) | 20 minutes | Same |
| D (Strategic Incubator) | 90 minutes per session | Same |

Pod D's longer timeout is intentional: strategic synthesis requires larger context windows and longer Director calls. It does not override the per-task token budget.
