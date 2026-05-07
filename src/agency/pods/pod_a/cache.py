"""Postgres-backed scout cache with 24-hour TTL.

Schema:
    CREATE TABLE IF NOT EXISTS scout_cache (
        full_name   TEXT        PRIMARY KEY,
        fetched_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        payload     JSONB       NOT NULL
    );

`get(full_name)` returns the cached payload only if `fetched_at` is within the
TTL; otherwise None. `put` upserts.

The interface is small enough that an in-memory implementation is provided for
tests that don't need a real database round-trip.
"""
from __future__ import annotations

import json
import time
from typing import Any, Protocol

import psycopg


class ScoutCache(Protocol):
    async def get(self, full_name: str) -> dict[str, Any] | None: ...
    async def put(self, full_name: str, payload: dict[str, Any]) -> None: ...
    async def setup(self) -> None: ...


class InMemoryScoutCache:
    """Process-local cache, useful in tests and dry-runs."""

    def __init__(self, ttl_seconds: int = 24 * 3600) -> None:
        self._ttl = ttl_seconds
        self._store: dict[str, tuple[float, dict[str, Any]]] = {}

    async def setup(self) -> None:  # noqa: D401
        return None

    async def get(self, full_name: str) -> dict[str, Any] | None:
        entry = self._store.get(full_name)
        if entry is None:
            return None
        ts, payload = entry
        if time.time() - ts > self._ttl:
            self._store.pop(full_name, None)
            return None
        return payload

    async def put(self, full_name: str, payload: dict[str, Any]) -> None:
        self._store[full_name] = (time.time(), payload)


class PostgresScoutCache:
    """Postgres-backed cache. Uses one short-lived connection per call.

    Acceptable for Pod A (≤50 candidates per shift). If we ever need higher
    throughput, swap in a psycopg pool — the Protocol stays the same.
    """

    def __init__(self, postgres_url: str, ttl_hours: int = 24) -> None:
        self._url = postgres_url
        self._ttl_hours = ttl_hours

    async def setup(self) -> None:
        async with await psycopg.AsyncConnection.connect(self._url) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "CREATE TABLE IF NOT EXISTS scout_cache ("
                    "  full_name TEXT PRIMARY KEY,"
                    "  fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                    "  payload JSONB NOT NULL"
                    ")"
                )
            await conn.commit()

    async def get(self, full_name: str) -> dict[str, Any] | None:
        async with (
            await psycopg.AsyncConnection.connect(self._url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT payload FROM scout_cache "
                "WHERE full_name = %s "
                "  AND fetched_at > NOW() - make_interval(hours => %s)",
                (full_name, self._ttl_hours),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            payload = row[0]
            if isinstance(payload, str):
                return json.loads(payload)  # type: ignore[no-any-return]
            assert isinstance(payload, dict)
            return payload

    async def put(self, full_name: str, payload: dict[str, Any]) -> None:
        async with (
            await psycopg.AsyncConnection.connect(self._url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "INSERT INTO scout_cache (full_name, fetched_at, payload) "
                "VALUES (%s, NOW(), %s::jsonb) "
                "ON CONFLICT (full_name) DO UPDATE "
                "SET fetched_at = EXCLUDED.fetched_at, payload = EXCLUDED.payload",
                (full_name, json.dumps(payload)),
            )
        await conn.commit()
