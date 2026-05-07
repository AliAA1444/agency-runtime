"""Shared pytest fixtures."""
from __future__ import annotations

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
