"""Transcript store lifecycle protocol for retention/rotation operations."""
from __future__ import annotations

from typing import Protocol


class TranscriptStoreLifecycle(Protocol):
    """Extended capability for transcript stores that support retention policies.

    Implementations must be conservative — entries linked to unresolved
    pending_approvals rows must not be expired or deleted.
    """

    async def expire_full_bodies(self, older_than_days: int) -> int:
        """Redact payload bodies older than `older_than_days`. Returns count."""
        ...

    async def delete_metadata(self, older_than_days: int) -> int:
        """Delete transcript rows (including metadata) older than `older_than_days`.
        Returns count.
        """
        ...
