"""Postgres-backed scout cache with 24-hour TTL and LRU size cap.

Schema:
    CREATE TABLE IF NOT EXISTS scout_cache (
        full_name        TEXT        PRIMARY KEY,
        fetched_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_accessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        payload          JSONB       NOT NULL
    );

`get(full_name)` returns the cached payload only if `fetched_at` is within the
TTL; otherwise None. `put` upserts. Both impls enforce a max-entries cap via
LRU eviction so the cache cannot grow without bound.

Size caps are tunable via env vars SCOUT_CACHE_INMEM_CAP and
SCOUT_CACHE_POSTGRES_CAP (see agency.config and Settings).
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from typing import Any, Protocol

import psycopg


class ScoutCache(Protocol):
    async def get(self, full_name: str) -> dict[str, Any] | None: ...
    async def put(self, full_name: str, payload: dict[str, Any]) -> None: ...
    async def setup(self) -> None: ...
    async def evict_oldest_if_over_cap(self, max_entries: int) -> int: ...


class InMemoryScoutCache:
    """Process-local cache, useful in tests and dry-runs."""

    def __init__(self, ttl_seconds: int = 24 * 3600, max_entries: int = 10_000) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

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
        self._store.move_to_end(full_name)
        return payload

    async def put(self, full_name: str, payload: dict[str, Any]) -> None:
        self._store[full_name] = (time.time(), payload)
        self._store.move_to_end(full_name)
        if len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    async def evict_oldest_if_over_cap(self, max_entries: int) -> int:
        evicted = 0
        while len(self._store) > max_entries:
            self._store.popitem(last=False)
            evicted += 1
        return evicted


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
                    "  full_name        TEXT        PRIMARY KEY,"
                    "  fetched_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                    "  payload          JSONB       NOT NULL"
                    ")"
                )
                await cur.execute(
                    "ALTER TABLE scout_cache "
                    "ADD COLUMN IF NOT EXISTS last_accessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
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
            await cur.execute(
                "UPDATE scout_cache SET last_accessed_at = NOW() WHERE full_name = %s",
                (full_name,),
            )
            await conn.commit()
            payload = row[0]
            if isinstance(payload, str):
                return json.loads(payload)  # type: ignore[no-any-return]
            assert isinstance(payload, dict)
            return payload

    async def put(self, full_name: str, payload: dict[str, Any]) -> None:
        async with await psycopg.AsyncConnection.connect(self._url) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "INSERT INTO scout_cache (full_name, fetched_at, last_accessed_at, payload) "
                    "VALUES (%s, NOW(), NOW(), %s::jsonb) "
                    "ON CONFLICT (full_name) DO UPDATE "
                    "SET fetched_at = EXCLUDED.fetched_at,"
                    "    last_accessed_at = EXCLUDED.last_accessed_at,"
                    "    payload = EXCLUDED.payload",
                    (full_name, json.dumps(payload)),
                )
            await conn.commit()

    async def evict_oldest_if_over_cap(self, max_entries: int) -> int:
        async with await psycopg.AsyncConnection.connect(self._url) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM scout_cache WHERE full_name IN ("
                    "  SELECT full_name FROM scout_cache"
                    "  ORDER BY last_accessed_at ASC"
                    "  LIMIT GREATEST(0, (SELECT COUNT(*) - %s FROM scout_cache))"
                    ")",
                    (max_entries,),
                )
                evicted = cur.rowcount if cur.rowcount is not None else 0
            await conn.commit()
        return evicted
