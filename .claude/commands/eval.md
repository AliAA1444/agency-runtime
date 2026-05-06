---
name: eval
description: Run the eval harness against the labeled historical dataset. Produces per-Pod precision/recall metrics written to ./eval/results/<timestamp>.json. Use to measure Supervisor decision quality and Director artifact correctness against gold-labeled examples.
argument-hint: "[--pod=A|B|C|D] [--metric=supervisor|director|all] [--dataset=PATH]"
---

## /eval

Runs the evaluation harness for the agency-runtime system. Measures the quality of Supervisor decisions and Director artifacts against a gold-labeled historical dataset.

## What it reads

| File / Directory | Purpose |
|-----------------|---------|
| `./eval/dataset/` | Root directory for all eval data |
| `./eval/dataset/supervisor/` | Gold-labeled Supervisor decision examples (JSON) |
| `./eval/dataset/director/` | Gold-labeled Director artifact examples, per Pod (JSON) |
| `./eval/dataset/schema.json` | Dataset schema version — must match current TypedDicts |

Each example file in `supervisor/` contains:
```json
{
  "example_id": "<string>",
  "pod": "A" | "B" | "C" | "D",
  "input": { ... },          // the Pod output passed to the Supervisor
  "gold_decision": "APPROVE" | "REJECT" | "ESCALATE",
  "gold_concerns": ["<string>"],
  "notes": "<human annotation>"
}
```

Each example file in `director/<pod>/` contains:
```json
{
  "example_id": "<string>",
  "pod": "A" | "B" | "C" | "D",
  "transcript": { ... },     // full debate transcript
  "gold_artifact": { ... },  // expected Director output
  "acceptable_variants": [   // alternative acceptable outputs
    { ... }
  ],
  "notes": "<human annotation>"
}
```

## What it produces

Results are written to `./eval/results/<ISO-8601-timestamp>/`:

```
./eval/results/2026-05-06T09-00-00/
├── summary.json          — aggregate metrics across all Pods and metrics
├── supervisor_eval.json  — per-example Supervisor decision results
├── director_eval_A.json  — per-example Director artifact results for Pod A
├── director_eval_B.json
├── director_eval_C.json
├── director_eval_D.json
└── errors.json           — examples where the eval harness itself failed
```

`summary.json` format:
```json
{
  "run_id": "<timestamp>",
  "dataset_version": "<from schema.json>",
  "supervisor": {
    "n": 120,
    "precision": 0.91,
    "recall": 0.88,
    "escalate_rate": 0.42,
    "false_approve_rate": 0.03
  },
  "director": {
    "A": { "n": 30, "field_accuracy": 0.87, "defer_rate": 0.10 },
    "B": { "n": 30, "field_accuracy": 0.83, "defer_rate": 0.07 },
    "D": { "n": 30, "field_accuracy": 0.79, "defer_rate": 0.13 }
  },
  "total_tokens_used": 94200,
  "estimated_cost_usd": 0.0145
}
```

## Metrics definitions

- **Supervisor precision**: fraction of APPROVE decisions where the gold label was also APPROVE.
- **Supervisor recall**: fraction of gold APPROVE examples that the Supervisor correctly APPROVEd.
- **false_approve_rate**: fraction of examples where Supervisor said APPROVE but gold was ESCALATE or REJECT. This is the safety-critical metric — minimize it.
- **Director field_accuracy**: for each required field in the artifact schema, what fraction of examples had a value within acceptable range (exact match for strings, ±10% for numbers, subset match for lists).
- **defer_rate**: fraction of examples where Director output DEFER rather than an artifact.

## Invocation

```
/eval
/eval --pod=A
/eval --metric=supervisor
/eval --dataset=./eval/custom_dataset/
```

Flags:
- `--pod=<A|B|C|D>`: evaluate only the specified Pod (default: all).
- `--metric=<supervisor|director|all>`: which metric to compute (default: all).
- `--dataset=<PATH>`: override the dataset root (default: `./eval/dataset/`).

## Entry point

```bash
python -m agency_runtime.cli eval [flags]
```

Defined in `src/agency_runtime/cli.py`. Uses the eval harness in `src/agency_runtime/eval/`.

## Notes

- Eval makes real LLM calls (Supervisor and Director are invoked live). Costs apply.
- Dataset examples are stored in version control. Do not modify gold labels without a reviewer sign-off — they are the ground truth for CI regression checks.
- If `schema.json` version does not match the current TypedDict version, eval exits with an error before making any LLM calls.
