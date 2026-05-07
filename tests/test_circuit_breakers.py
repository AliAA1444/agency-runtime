"""Tests for the three-layer circuit breakers."""
from __future__ import annotations

import asyncio

import pytest

from agency.circuit_breakers import InMemoryShiftBudget, TokenBudget, task_timeout
from agency.config import WIND_DOWN_PCT
from agency.exceptions import BudgetExceeded, TaskTimedOut


class TestTokenBudget:
    def test_remaining_starts_at_limit(self) -> None:
        b = TokenBudget(limit=1000)
        assert b.remaining == 1000
        assert b.consumed == 0

    def test_can_spend_within_limit(self) -> None:
        b = TokenBudget(limit=1000)
        assert b.can_spend(0) is True
        assert b.can_spend(500) is True
        assert b.can_spend(1000) is True

    def test_can_spend_exceeds_limit(self) -> None:
        b = TokenBudget(limit=1000)
        assert b.can_spend(1001) is False

    def test_record_within_limit(self) -> None:
        b = TokenBudget(limit=1000)
        b.record(300)
        assert b.consumed == 300
        assert b.remaining == 700

    def test_record_exceeds_limit_raises(self) -> None:
        b = TokenBudget(limit=1000)
        b.record(800)
        with pytest.raises(BudgetExceeded):
            b.record(300)
        # Failed record must not have mutated state
        assert b.consumed == 800

    def test_negative_limit_raises(self) -> None:
        with pytest.raises(ValueError):
            TokenBudget(limit=-1)

    def test_negative_record_raises(self) -> None:
        b = TokenBudget(limit=1000)
        with pytest.raises(ValueError):
            b.record(-1)

    def test_negative_can_spend_raises(self) -> None:
        b = TokenBudget(limit=1000)
        with pytest.raises(ValueError):
            b.can_spend(-1)


class TestShiftBudget:
    @pytest.mark.asyncio
    async def test_initial_state_accepts_tasks(self) -> None:
        b = InMemoryShiftBudget(limit=1000)
        assert await b.can_accept_new_task(500) is True
        assert await b.is_in_winddown() is False

    @pytest.mark.asyncio
    async def test_winddown_triggers_at_85_pct(self) -> None:
        b = InMemoryShiftBudget(limit=1000)
        threshold = int(1000 * WIND_DOWN_PCT)  # 850
        await b.record_consumption(threshold - 1)
        assert await b.is_in_winddown() is False
        await b.record_consumption(1)
        # Now consumed == 850, exactly the threshold
        assert await b.is_in_winddown() is True

    @pytest.mark.asyncio
    async def test_winddown_blocks_new_tasks(self) -> None:
        b = InMemoryShiftBudget(limit=1000)
        await b.record_consumption(int(1000 * WIND_DOWN_PCT))
        assert await b.can_accept_new_task(1) is False

    @pytest.mark.asyncio
    async def test_record_exceeds_limit_raises(self) -> None:
        b = InMemoryShiftBudget(limit=1000)
        await b.record_consumption(900)
        with pytest.raises(BudgetExceeded):
            await b.record_consumption(200)

    @pytest.mark.asyncio
    async def test_negative_record_raises(self) -> None:
        b = InMemoryShiftBudget(limit=1000)
        with pytest.raises(ValueError):
            await b.record_consumption(-1)


class TestInMemoryShiftBudgetConcurrency:
    @pytest.mark.asyncio
    async def test_concurrent_record_consumption_does_not_lose_updates(self) -> None:
        budget = InMemoryShiftBudget(limit=1_000_000)
        await asyncio.gather(*[budget.record_consumption(1000) for _ in range(100)])
        assert await budget._read_consumed() == 100_000

    @pytest.mark.asyncio
    async def test_atomic_primitive_used(self) -> None:
        import inspect
        import agency.circuit_breakers as cb_mod

        src = inspect.getsource(cb_mod.InMemoryShiftBudget._atomic_increment)
        assert "async with self._lock" in src

        src_record = inspect.getsource(cb_mod.ShiftBudget.record_consumption)
        assert "_atomic_increment" in src_record
        assert "_read_consumed" not in src_record


class TestTaskTimeout:
    @pytest.mark.asyncio
    async def test_completes_within_timeout(self) -> None:
        # Should complete instantly without raising.
        async with task_timeout(seconds=10):
            await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_raises_on_timeout(self) -> None:
        # 0-second deadline is already in the past at the first await,
        # so the protected block must raise. No real sleep needed.
        with pytest.raises(TaskTimedOut):
            async with task_timeout(seconds=0):
                await asyncio.sleep(0.05)
