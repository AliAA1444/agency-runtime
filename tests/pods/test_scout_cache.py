"""Tests for ScoutCache LRU eviction and size cap (Fix 5)."""
from __future__ import annotations

from typing import Any

import pytest

from agency.pods.pod_a.cache import InMemoryScoutCache


class TestInMemoryLRUEviction:
    @pytest.mark.asyncio
    async def test_lru_eviction_at_cap(self) -> None:
        cache = InMemoryScoutCache(max_entries=5)
        for i in range(7):
            await cache.put(f"repo/{i}", {"i": i})
        assert len(cache._store) == 5
        # Oldest two (repo/0, repo/1) must have been evicted
        assert await cache.get("repo/0") is None
        assert await cache.get("repo/1") is None
        for i in range(2, 7):
            assert await cache.get(f"repo/{i}") is not None

    @pytest.mark.asyncio
    async def test_lru_promotes_on_get(self) -> None:
        cache = InMemoryScoutCache(max_entries=3)
        for name in ("A", "B", "C"):
            await cache.put(name, {})
        # Access A — it should move to the end (most-recently-used)
        await cache.get("A")
        # Insert D — B (now LRU) should be evicted, A should survive
        await cache.put("D", {})
        assert await cache.get("B") is None
        assert await cache.get("A") is not None

    @pytest.mark.asyncio
    async def test_ttl_still_works(self, monkeypatch: Any) -> None:
        fake_time = [1_000_000.0]
        monkeypatch.setattr("agency.pods.pod_a.cache.time.time", lambda: fake_time[0])

        cache = InMemoryScoutCache(ttl_seconds=3600, max_entries=100)
        await cache.put("old/repo", {"data": "x"})

        # Advance past TTL
        fake_time[0] += 3601.0
        result = await cache.get("old/repo")
        assert result is None
        assert "old/repo" not in cache._store

    @pytest.mark.asyncio
    async def test_evict_oldest_if_over_cap_returns_count(self) -> None:
        cache = InMemoryScoutCache(max_entries=100)
        for i in range(10):
            await cache.put(f"repo/{i}", {})
        evicted = await cache.evict_oldest_if_over_cap(7)
        assert evicted == 3
        assert len(cache._store) == 7

    @pytest.mark.asyncio
    async def test_evict_oldest_if_over_cap_noop_when_under(self) -> None:
        cache = InMemoryScoutCache(max_entries=100)
        for i in range(5):
            await cache.put(f"repo/{i}", {})
        evicted = await cache.evict_oldest_if_over_cap(10)
        assert evicted == 0
        assert len(cache._store) == 5
