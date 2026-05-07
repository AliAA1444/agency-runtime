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


class FileContentDrift(AgencyError):
    """File content changed between debate-time and execute-time.

    Raised by execute.py when the SHA-256 of the live file content does not
    match the SHA-256 recorded when Pod B's debate reasoned over the file.
    """

    def __init__(
        self,
        file: str,
        debate_sha: str,
        current_sha: str,
        debate_timestamp: object,
    ) -> None:
        self.file = file
        self.debate_sha = debate_sha
        self.current_sha = current_sha
        self.debate_timestamp = debate_timestamp
        super().__init__(
            f"Drift detected on {file!r}: "
            f"debate_sha={debate_sha[:12]}… current_sha={current_sha[:12]}…"
        )
