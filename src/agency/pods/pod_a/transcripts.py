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
In-memory implementation provided for tests.
"""
from __future__ import annotations

import json
from typing import Any, Protocol
from uuid import uuid4

import psycopg

from agency.state import DebateOutcome


class TranscriptStore(Protocol):
    async def setup(self) -> None: ...
    async def save(self, task_id: str, payload: dict[str, Any]) -> str: ...


class InMemoryTranscriptStore:
    """Process-local store for tests and dry-runs."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    async def setup(self) -> None:
        return None

    async def save(self, task_id: str, payload: dict[str, Any]) -> str:
        transcript_id = str(uuid4())
        self._store[transcript_id] = payload
        return transcript_id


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
