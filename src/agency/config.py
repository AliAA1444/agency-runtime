"""Centralized configuration for the agency-runtime.

Hard-coded operational constants live at module level. Runtime secrets and
URLs come from environment variables via the Settings class.
"""
from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Operational constants — do not change without updating CLAUDE.md and
# .claude/workflows/circuit-breakers.md.
# ---------------------------------------------------------------------------

SHIFT_START_HOUR: int = 9
SHIFT_END_HOUR: int = 17

DAILY_TOKEN_BUDGET: int = 70_000_000
DAILY_TASK_LIMIT: int = 50
WIND_DOWN_PCT: float = 0.85
DEFAULT_TASK_TOKEN_BUDGET: int = 50_000

GRAPH_RECURSION_LIMIT: int = 25

# ScoutCache size caps. In-memory cap is per-process and ephemeral; Postgres cap
# persists across shifts and tolerates a larger working set. Both are tunable via
# env vars (SCOUT_CACHE_INMEM_CAP, SCOUT_CACHE_POSTGRES_CAP) through Settings.
SCOUT_CACHE_INMEM_CAP: int = 10_000
SCOUT_CACHE_POSTGRES_CAP: int = 50_000

POD_TIMEOUT_SECONDS: dict[str, int] = {
    "A": 1200,
    "B": 1200,
    "C": 1200,
    "D": 5400,
}

# ---------------------------------------------------------------------------
# Model routing.
#
# Updated 2026-05-07: Moonshot AI exclusively (single billing provider).
# DeepSeek is no longer used. All roles go through api.moonshot.ai via the
# OpenAI-compatible `openai` Python package. The `anthropic` package is
# intentionally NOT a dependency.
#
# Model strings — verify against https://platform.moonshot.ai/docs before
# each deployment; Moonshot model identifiers can change between releases.
#   kimi-k2.5  → fast/cheap workhorse (8k-context variant)
#   kimi-k2.6  → higher-quality synthesis (supervisor and director)
# ---------------------------------------------------------------------------

MODEL_ROUTING: dict[str, str] = {
    "workhorse": "kimi-k2.5",
    "supervisor": "kimi-k2.6",
    "director": "kimi-k2.6",
}

ROLE_TO_PROVIDER: dict[str, str] = {
    "workhorse": "moonshot",
    "supervisor": "moonshot",
    "director": "moonshot",
}

PROVIDER_BASE_URLS: dict[str, str] = {
    "moonshot": "https://api.moonshot.ai/v1",
}

# Cost per token in USD. Values are cache-MISS prices (conservative upper
# bound for budgeting). Verify against the Moonshot dashboard before relying
# on these for production cost projections.
#
# Source: Moonshot AI public pricing, approximations recorded 2026-05-07.
# MUST be re-verified before each shift roll-up.
#
#   kimi-k2.5: input ~$0.15 / 1M | output ~$0.60 / 1M  (workhorse)
#   kimi-k2.6: input ~$0.60 / 1M | output ~$2.50 / 1M  (supervisor/director)
COST_PER_TOKEN_USD: dict[str, dict[str, float]] = {
    "kimi-k2.5": {
        "input": 0.15 / 1_000_000,
        "output": 0.60 / 1_000_000,
    },
    "kimi-k2.6": {
        "input": 0.60 / 1_000_000,
        "output": 2.50 / 1_000_000,
    },
}


class Settings(BaseSettings):
    """Runtime configuration loaded from .env."""

    moonshot_api_key: str = Field(default="", description="Moonshot (Kimi) API key")
    postgres_url: str = Field(default="", description="Postgres DSN")
    github_token: str = Field(
        default="",
        description="Optional GitHub PAT — raises rate limit from 60 to 5000 req/hr",
    )
    dev_mode: bool = Field(
        default=False,
        description=(
            "Enables the force_decision test hook in the Supervisor. "
            "Must NEVER be True in production. Loaded from DEV_MODE env var. "
            "Accepts true/1/yes (case-insensitive); anything else is False."
        ),
    )
    scout_cache_inmem_cap: int = Field(
        default=SCOUT_CACHE_INMEM_CAP,
        description="Max entries for InMemoryScoutCache (SCOUT_CACHE_INMEM_CAP env var)",
    )
    scout_cache_postgres_cap: int = Field(
        default=SCOUT_CACHE_POSTGRES_CAP,
        description="Max entries for PostgresScoutCache (SCOUT_CACHE_POSTGRES_CAP env var)",
    )
    transcript_retention_days_full: int = Field(
        default=90,
        description="Days to retain full transcript bodies (TRANSCRIPT_RETENTION_DAYS_FULL)",
    )
    transcript_retention_days_metadata: int = Field(
        default=365,
        description="Days to retain transcript metadata (TRANSCRIPT_RETENTION_DAYS_METADATA)",
    )

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
