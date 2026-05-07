"""Exception hierarchy for the agency-runtime."""
from __future__ import annotations


class AgencyError(Exception):
    """Base for all agency-runtime errors."""


class BudgetExceeded(AgencyError):
    """A token budget would be exceeded by the requested operation."""


class SchemaValidationFailure(AgencyError):
    """LLM output failed Pydantic validation after the retry attempt."""


class TaskTimedOut(AgencyError):
    """Wall-clock timeout exceeded for a task."""


class PodFailure(AgencyError):
    """Pod-level failure (catch-all for orchestrator-detected failures)."""
