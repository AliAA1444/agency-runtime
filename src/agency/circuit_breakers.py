"""Three-layer circuit breaker primitives.

Layer 1 (per-LLM-call max_tokens) is enforced inside the LLM wrapper.
Layer 2 (per-task and per-shift token budgets) lives here.
Layer 3 (graph recursion limit) is a LangGraph compile-time setting; the
constant lives in `agency.config` and is applied at graph construction.

`task_timeout` provides the wall-clock timeout primitive enforced per
Pod task by the orchestrator.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from .config import WIND_DOWN_PCT
from .exceptions import BudgetExceeded, TaskTimedOut


class TokenBudget:
    """Layer 2 (per-task): tracks token spend against a fixed limit."""

    def __init__(self, limit: int) -> None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        self._limit = limit
        self._consumed = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def consumed(self) -> int:
        return self._consumed

    @property
    def remaining(self) -> int:
        return self._limit - self._consumed

    def can_spend(self, tokens: int) -> bool:
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        return self._consumed + tokens <= self._limit

    def record(self, tokens: int) -> None:
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        if not self.can_spend(tokens):
            raise BudgetExceeded(
                f"recording {tokens} tokens would exceed task limit "
                f"{self._limit} (consumed={self._consumed})"
            )
        self._consumed += tokens


class ShiftBudget:
    """Layer 2 (global): per-shift token tracking with wind-down threshold.

    Production deployments back this with Postgres so state survives process
    restarts within a shift. Subclasses provide the storage. The base class
    is abstract on `_read_consumed` and `_write_consumed`.
    """

    def __init__(self, limit: int, dsn: str | None = None) -> None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        self._limit = limit
        self._dsn = dsn

    @property
    def limit(self) -> int:
        return self._limit

    async def _read_consumed(self) -> int:
        raise NotImplementedError

    async def _write_consumed(self, value: int) -> None:
        raise NotImplementedError

    async def can_accept_new_task(self, est_tokens: int) -> bool:
        if est_tokens < 0:
            raise ValueError("est_tokens must be non-negative")
        if await self.is_in_winddown():
            return False
        consumed = await self._read_consumed()
        return consumed + est_tokens <= self._limit

    async def record_consumption(self, tokens: int) -> None:
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        consumed = await self._read_consumed()
        new_value = consumed + tokens
        if new_value > self._limit:
            raise BudgetExceeded(
                f"recording {tokens} tokens would exceed shift limit "
                f"{self._limit} (consumed={consumed})"
            )
        await self._write_consumed(new_value)

    async def is_in_winddown(self) -> bool:
        consumed = await self._read_consumed()
        return consumed >= int(self._limit * WIND_DOWN_PCT)


class InMemoryShiftBudget(ShiftBudget):
    """Test/dev implementation backed by a single in-process integer."""

    def __init__(self, limit: int) -> None:
        super().__init__(limit)
        self._consumed = 0
        self._lock = asyncio.Lock()

    async def _read_consumed(self) -> int:
        return self._consumed

    async def _write_consumed(self, value: int) -> None:
        async with self._lock:
            self._consumed = value


@asynccontextmanager
async def task_timeout(seconds: int) -> AsyncIterator[None]:
    """Layer 3 (wall-clock): cancel the protected block after `seconds`.

    Implemented with `asyncio.timeout` (Python 3.11+ context-manager API).
    Translates the underlying TimeoutError into the project's TaskTimedOut.
    """
    try:
        async with asyncio.timeout(seconds):
            yield
    except TimeoutError as exc:
        raise TaskTimedOut(f"task exceeded {seconds}s wall-clock limit") from exc
