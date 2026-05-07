"""Shared pytest fixtures."""
from __future__ import annotations

from collections.abc import Generator

import pytest

from agency.circuit_breakers import InMemoryShiftBudget, TokenBudget
from agency.supervisor import set_shift_budget


@pytest.fixture
def task_budget() -> TokenBudget:
    return TokenBudget(limit=10_000)


@pytest.fixture
def shift_budget() -> InMemoryShiftBudget:
    return InMemoryShiftBudget(limit=1_000_000)


@pytest.fixture
def fake_postgres_url() -> str:
    return "postgresql://test:test@localhost:5432/test_db"


@pytest.fixture(autouse=True)
def _supervisor_shift_budget_global() -> None:
    """Ensure the Supervisor shift budget singleton is always initialized.

    Every test that runs through the full LangGraph graph needs this.
    Tests that want to override it can call set_shift_budget() themselves.
    """
    set_shift_budget(InMemoryShiftBudget(limit=100_000_000))


@pytest.fixture(autouse=True)
def _dev_mode_enabled(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Enable dev_mode for all tests so force_decision hook is reachable.

    Individual tests that need to assert production behavior (dev_mode=False)
    can override with their own monkeypatch.setattr call, which takes effect
    after this autouse fixture and reverts cleanly at teardown.
    """
    monkeypatch.setattr("agency.supervisor.node._settings.dev_mode", True)
    yield
