# rotate-transcripts — Operator Workflow

## When to run

Run once per week (or on demand) to enforce the retention policy defined in `Settings`:
- `transcript_retention_days_full` (default: 90) — days to keep full debate payloads.
- `transcript_retention_days_metadata` (default: 365) — days to keep transcript rows at all.

There is no automated schedule. The operation is manual-only and idempotent.

## What it does

1. For Pod A and Pod B Postgres transcript stores:
   - **expire_full_bodies**: Replaces the `payload` column with `{"redacted": true}` for rows older than `transcript_retention_days_full` days. Rows linked to an unresolved `pending_approvals` entry are skipped.
   - **delete_metadata**: Deletes rows older than `transcript_retention_days_metadata` days (also skipping unresolved approvals).
2. Prints a JSON summary to stdout.

## How to run

```bash
agency rotate-transcripts
```

Requires `POSTGRES_URL` set in the environment (or `.env`).

## Expected output

```json
{
  "pod_a": {"bodies_expired": 12, "metadata_deleted": 3},
  "pod_b": {"bodies_expired": 7, "metadata_deleted": 1}
}
```

## Acceptable failure modes

- **Zero counts**: Normal if no transcripts have aged past the thresholds.
- **Connection error**: The operation is fully atomic per statement. Re-run after fixing the DB connection. No partial state is left behind.
- **Rows skipped due to pending approvals**: Expected — those transcripts are retained until the approval is resolved. They will be picked up in a future run.
