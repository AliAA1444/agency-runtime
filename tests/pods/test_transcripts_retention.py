"""Tests for transcript retention/rotation lifecycle (Fix 6)."""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from agency.pods.pod_a.transcripts import InMemoryTranscriptStore as PodAStore
from agency.pods.pod_b.transcripts import InMemoryTranscriptStore as PodBStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NOW = 1_000_000.0
_DAYS = 86400


def _days_ago(n: int) -> float:
    return _NOW - n * _DAYS


# ---------------------------------------------------------------------------
# Pod A in-memory retention
# ---------------------------------------------------------------------------


class TestPodAInMemoryRetention:
    @pytest.mark.asyncio
    async def test_full_body_expired(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("agency.pods.pod_a.transcripts.time.time", lambda: _NOW)
        store = PodAStore()

        old_id = await store.save("t-old", {"task_id": "t-old", "data": "old"})
        recent_id = await store.save("t-new", {"task_id": "t-new", "data": "new"})

        # Backdate the old entry
        store._created_at[old_id] = _days_ago(100)
        store._created_at[recent_id] = _days_ago(30)

        count = await store.expire_full_bodies(90)

        assert count == 1
        # Old entry body is redacted but still present
        assert store._store[old_id] == {"redacted": True, "task_id": "t-old"}
        # Recent entry is untouched
        assert store._store[recent_id]["data"] == "new"

    @pytest.mark.asyncio
    async def test_metadata_deleted(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("agency.pods.pod_a.transcripts.time.time", lambda: _NOW)
        store = PodAStore()

        very_old_id = await store.save("t1", {"task_id": "t1"})
        mid_id = await store.save("t2", {"task_id": "t2"})

        store._created_at[very_old_id] = _days_ago(400)
        store._created_at[mid_id] = _days_ago(200)

        count = await store.delete_metadata(365)

        assert count == 1
        assert very_old_id not in store._store
        assert mid_id in store._store

    @pytest.mark.asyncio
    async def test_expire_idempotent(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("agency.pods.pod_a.transcripts.time.time", lambda: _NOW)
        store = PodAStore()
        tid = await store.save("t", {"task_id": "t", "data": "x"})
        store._created_at[tid] = _days_ago(100)

        count1 = await store.expire_full_bodies(90)
        count2 = await store.expire_full_bodies(90)

        assert count1 == 1
        assert count2 == 0  # already redacted


# ---------------------------------------------------------------------------
# Pod B in-memory retention (same logic, separate class)
# ---------------------------------------------------------------------------


class TestPodBInMemoryRetention:
    @pytest.mark.asyncio
    async def test_full_body_expired(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("agency.pods.pod_b.transcripts.time.time", lambda: _NOW)
        store = PodBStore()
        tid = await store.save("tb1", {"task_id": "tb1", "data": "old"})
        store._created_at[tid] = _days_ago(100)

        count = await store.expire_full_bodies(90)

        assert count == 1
        assert store._store[tid]["redacted"] is True

    @pytest.mark.asyncio
    async def test_metadata_deleted(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("agency.pods.pod_b.transcripts.time.time", lambda: _NOW)
        store = PodBStore()
        tid = await store.save("tb2", {"task_id": "tb2"})
        store._created_at[tid] = _days_ago(400)

        count = await store.delete_metadata(365)

        assert count == 1
        assert tid not in store._store


# ---------------------------------------------------------------------------
# CLI: rotate-transcripts
# ---------------------------------------------------------------------------


class TestCliRotateTranscripts:
    def test_cli_calls_both_stores_and_outputs_json(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        mock_a = AsyncMock()
        mock_a.expire_full_bodies = AsyncMock(return_value=5)
        mock_a.delete_metadata = AsyncMock(return_value=2)

        mock_b = AsyncMock()
        mock_b.expire_full_bodies = AsyncMock(return_value=3)
        mock_b.delete_metadata = AsyncMock(return_value=1)

        with (
            patch("agency.cli.PodAStore", return_value=mock_a),
            patch("agency.cli.PodBStore", return_value=mock_b),
            patch("agency.cli.Settings"),
        ):
            from agency.cli import main

            main(["rotate-transcripts"])

        captured = capsys.readouterr()
        summary = json.loads(captured.out)

        assert summary["pod_a"]["bodies_expired"] == 5
        assert summary["pod_a"]["metadata_deleted"] == 2
        assert summary["pod_b"]["bodies_expired"] == 3
        assert summary["pod_b"]["metadata_deleted"] == 1

        mock_a.expire_full_bodies.assert_awaited_once()
        mock_a.delete_metadata.assert_awaited_once()
        mock_b.expire_full_bodies.assert_awaited_once()
        mock_b.delete_metadata.assert_awaited_once()
