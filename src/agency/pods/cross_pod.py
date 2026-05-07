"""Cross-pod task queue for follow-up suggestions.

Pod A's Director can SUGGEST a follow-up in its QualityReport artifact
(via the optional `follow_up_suggestion` field). Pod A's node then calls
`emit_follow_up` to enqueue it. The actual consumer (dispatching the queued
task to the graph) is out of scope until Prompt 5.

The Director NEVER directly invokes another pod; this keeps the suggestion
path declarative (structured output) and the actuation in code.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

import psycopg

from agency.state import PodId

log = logging.getLogger(__name__)


class FollowUpTask:
    """Immutable record of a cross-pod follow-up request."""

    __slots__ = (
        "follow_up_id",
        "origin_task_id",
        "origin_pod",
        "target_pod",
        "payload",
        "priority",
        "reason",
        "created_at",
    )

    def __init__(
        self,
        *,
        follow_up_id: str,
        origin_task_id: str,
        origin_pod: PodId,
        target_pod: PodId,
        payload: dict[str, Any],
        priority: int,
        reason: str,
        created_at: datetime,
    ) -> None:
        self.follow_up_id = follow_up_id
        self.origin_task_id = origin_task_id
        self.origin_pod = origin_pod
        self.target_pod = target_pod
        self.payload = payload
        self.priority = priority
        self.reason = reason
        self.created_at = created_at


class TaskQueue(Protocol):
    async def setup(self) -> None: ...
    async def enqueue(self, task: FollowUpTask) -> str: ...


class InMemoryTaskQueue:
    """Process-local queue for tests and dry-runs."""

    def __init__(self) -> None:
        self._tasks: list[FollowUpTask] = []

    async def setup(self) -> None:
        return None

    async def enqueue(self, task: FollowUpTask) -> str:
        self._tasks.append(task)
        return task.follow_up_id

    def pending(self) -> list[FollowUpTask]:
        return list(self._tasks)


class PostgresTaskQueue:
    """Postgres-backed queue.

    Schema:
        CREATE TABLE IF NOT EXISTS follow_up_tasks (
            id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
            origin_task_id  TEXT        NOT NULL,
            origin_pod      TEXT        NOT NULL,
            target_pod      TEXT        NOT NULL,
            payload         JSONB       NOT NULL,
            priority        INT         NOT NULL,
            reason          TEXT        NOT NULL,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            picked_up_at    TIMESTAMPTZ
        );
    """

    def __init__(self, postgres_url: str) -> None:
        self._url = postgres_url

    async def setup(self) -> None:
        async with await psycopg.AsyncConnection.connect(self._url) as conn, conn.cursor() as cur:
            await cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
            await cur.execute(
                "CREATE TABLE IF NOT EXISTS follow_up_tasks ("
                "  id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),"
                "  origin_task_id  TEXT        NOT NULL,"
                "  origin_pod      TEXT        NOT NULL,"
                "  target_pod      TEXT        NOT NULL,"
                "  payload         JSONB       NOT NULL,"
                "  priority        INT         NOT NULL,"
                "  reason          TEXT        NOT NULL,"
                "  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                "  picked_up_at    TIMESTAMPTZ"
                ")"
            )
            await conn.commit()

    async def enqueue(self, task: FollowUpTask) -> str:
        async with await psycopg.AsyncConnection.connect(self._url) as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO follow_up_tasks "
                "(origin_task_id, origin_pod, target_pod, payload, priority, reason) "
                "VALUES (%s, %s, %s, %s::jsonb, %s, %s) "
                "RETURNING id::text",
                (
                    task.origin_task_id,
                    task.origin_pod,
                    task.target_pod,
                    json.dumps(task.payload),
                    task.priority,
                    task.reason,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            row_id = row[0]
            assert isinstance(row_id, str)
            await conn.commit()
        return row_id


async def emit_follow_up(
    *,
    origin_task_id: str,
    origin_pod: str,
    target_pod: str,
    payload: dict[str, Any],
    priority: int,
    reason: str,
    queue: TaskQueue,
) -> str:
    """Enqueue a cross-pod follow-up request. Returns the follow_up_id."""
    task = FollowUpTask(
        follow_up_id=str(uuid4()),
        origin_task_id=origin_task_id,
        origin_pod=origin_pod,  # type: ignore[arg-type]
        target_pod=target_pod,  # type: ignore[arg-type]
        payload=payload,
        priority=priority,
        reason=reason,
        created_at=datetime.now(UTC),
    )
    result = await queue.enqueue(task)
    log.info(
        "cross-pod follow-up queued: %s → Pod %s (origin=%s, priority=%d)",
        origin_task_id,
        target_pod,
        origin_pod,
        priority,
    )
    return result
