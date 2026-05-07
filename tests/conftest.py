"""Shared pytest fixtures."""
from __future__ import annotations

import pytest

from agency.circuit_breakers import InMemoryShiftBudget, TokenBudget


@pytest.fixture
def task_budget() -> TokenBudget:
    return TokenBudget(limit=10_000)


@pytest.fixture
def shift_budget() -> InMemoryShiftBudget:
    return InMemoryShiftBudget(limit=1_000_000)


@pytest.fixture
def fake_postgres_url() -> str:
    return "postgresql://test:test@localhost:5432/test_db"
