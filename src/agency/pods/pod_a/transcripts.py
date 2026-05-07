"""Debate transcript persistence for Pod A.

Schema:
    CREATE TABLE IF NOT EXISTS pod_a_transcripts (
        id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
        task_id    TEXT        NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        payload    JSONB       NOT NULL
    );
    CREATE INDEX IF NOT EXISTS pod_a_transcripts_task_id_idx
        ON pod_a_transcripts(task_id);

`save` inserts one row and returns the UUID string. `setup` is idempotent.
In-memory implementation provided for tests. Both implementations support
retention/rotation via `expire_full_bodies` and `delete_metadata`.
"""
from __future__ import annotations

import json
import time
from typing import Any, Protocol
from uuid import uuid4

import psycopg

from agency.state import DebateOutcome


class TranscriptStore(Protocol):
    async def setup(self) -> None: ...
    async def save(self, task_id: str, payload: dict[str, Any]) -> str: ...
    async def expire_full_bodies(self, older_than_days: int) -> int: ...
    async def delete_metadata(self, older_than_days: int) -> int: ...


class InMemoryTranscriptStore:
    """Process-local store for tests and dry-runs."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}
        self._created_at: dict[str, float] = {}

    async def setup(self) -> None:
        return None

    async def save(self, task_id: str, payload: dict[str, Any]) -> str:
        transcript_id = str(uuid4())
        self._store[transcript_id] = payload
        self._created_at[transcript_id] = time.time()
        return transcript_id

    async def expire_full_bodies(self, older_than_days: int) -> int:
        cutoff = time.time() - older_than_days * 86400
        expired = 0
        for tid, ts in self._created_at.items():
            if ts < cutoff and self._store.get(tid, {}).get("redacted") is not True:
                task_id = self._store[tid].get("task_id", "")
                self._store[tid] = {"redacted": True, "task_id": task_id}
                expired += 1
        return expired

    async def delete_metadata(self, older_than_days: int) -> int:
        cutoff = time.time() - older_than_days * 86400
        to_delete = [tid for tid, ts in self._created_at.items() if ts < cutoff]
        for tid in to_delete:
            self._store.pop(tid, None)
            self._created_at.pop(tid, None)
        return len(to_delete)


class PostgresTranscriptStore:
    """Postgres-backed store. One short-lived connection per save."""

    def __init__(self, postgres_url: str) -> None:
        self._url = postgres_url

    async def setup(self) -> None:
        async with await psycopg.AsyncConnection.connect(self._url) as conn:
            async with conn.cursor() as cur:
                await cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
                await cur.execute(
                    "CREATE TABLE IF NOT EXISTS pod_a_transcripts ("
                    "  id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),"
                    "  task_id    TEXT        NOT NULL,"
                    "  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                    "  payload    JSONB       NOT NULL"
                    ")"
                )
                await cur.execute(
                    "CREATE INDEX IF NOT EXISTS pod_a_transcripts_task_id_idx"
                    " ON pod_a_transcripts(task_id)"
                )
            await conn.commit()

    async def save(self, task_id: str, payload: dict[str, Any]) -> str:
        async with await psycopg.AsyncConnection.connect(self._url) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "INSERT INTO pod_a_transcripts (task_id, payload) "
                    "VALUES (%s, %s::jsonb) "
                    "RETURNING id::text",
                    (task_id, json.dumps(payload)),
                )
                row = await cur.fetchone()
                assert row is not None
                transcript_id = row[0]
                assert isinstance(transcript_id, str)
            await conn.commit()
        return transcript_id

    async def expire_full_bodies(self, older_than_days: int) -> int:
        async with await psycopg.AsyncConnection.connect(self._url) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE pod_a_transcripts "
                    "   SET payload = jsonb_build_object('redacted', true) "
                    " WHERE created_at < NOW() - make_interval(days => %s) "
                    "   AND id::text NOT IN ("
                    "     SELECT transcript_link FROM pending_approvals"
                    "      WHERE resolved_at IS NULL"
                    "   )",
                    (older_than_days,),
                )
                count = cur.rowcount or 0
            await conn.commit()
        return count

    async def delete_metadata(self, older_than_days: int) -> int:
        async with await psycopg.AsyncConnection.connect(self._url) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM pod_a_transcripts "
                    " WHERE created_at < NOW() - make_interval(days => %s) "
                    "   AND id::text NOT IN ("
                    "     SELECT transcript_link FROM pending_approvals"
                    "      WHERE resolved_at IS NULL"
                    "   )",
                    (older_than_days,),
                )
                count = cur.rowcount or 0
            await conn.commit()
        return count


async def save_transcript(
    task_id: str,
    debates: list[DebateOutcome],
    store: TranscriptStore,
) -> str:
    """Serialize `debates` and persist to `store`. Returns the transcript id."""
    payload: dict[str, Any] = {
        "task_id": task_id,
        "debates": [d.model_dump(mode="json") for d in debates],
    }
    return await store.save(task_id, payload)
