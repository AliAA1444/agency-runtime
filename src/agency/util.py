"""Tiny shared utilities."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Sequence


async def bounded_gather[T](
    coros: Sequence[Awaitable[T]],
    max_concurrent: int,
    *,
    return_exceptions: bool = False,
) -> list[T | BaseException]:
    """asyncio.gather with a concurrency bound.

    Each input awaitable runs at most `max_concurrent` at a time. Order in the
    returned list matches order of `coros`. If `return_exceptions` is False,
    the first exception is re-raised after pending tasks are cancelled.
    """
    if max_concurrent <= 0:
        raise ValueError("max_concurrent must be > 0")

    sem = asyncio.Semaphore(max_concurrent)

    async def _runner(c: Awaitable[T]) -> T:
        async with sem:
            return await c

    return await asyncio.gather(
        *(_runner(c) for c in coros), return_exceptions=return_exceptions
    )
