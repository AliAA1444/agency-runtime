"""Tests for Pod A scout (deterministic GitHub fetching)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from agency.pods.pod_a.cache import InMemoryScoutCache
from agency.pods.pod_a.scout import (
    LANGUAGES_BY_FOCUS,
    MAX_STARS,
    MIN_STARS,
    RECENCY_NEWER_DAYS,
    RECENCY_OLDER_DAYS,
    _build_search_query,
    _candidate_from_payload,
    _contributor_concentration,
    scout_candidates,
)
from tests.pods.conftest import MockGitHubTransport, _make_github_item

# ---------------------------------------------------------------------------
# _build_search_query
# ---------------------------------------------------------------------------


def test_build_search_query_contains_star_range() -> None:
    now = datetime(2025, 11, 1, tzinfo=UTC)
    q = _build_search_query("python", now)
    assert f"stars:{MIN_STARS}..{MAX_STARS}" in q


def test_build_search_query_contains_date_range() -> None:
    now = datetime(2025, 11, 1, tzinfo=UTC)
    q = _build_search_query("typescript", now)
    older = (now - timedelta(days=RECENCY_OLDER_DAYS)).date().isoformat()
    newer = (now - timedelta(days=RECENCY_NEWER_DAYS)).date().isoformat()
    assert f"pushed:{older}..{newer}" in q


def test_build_search_query_contains_language() -> None:
    now = datetime(2025, 11, 1, tzinfo=UTC)
    for lang in LANGUAGES_BY_FOCUS["developer-tools"]:
        q = _build_search_query(lang, now)
        assert f"language:{lang}" in q


def test_build_search_query_contains_license() -> None:
    now = datetime(2025, 11, 1, tzinfo=UTC)
    q = _build_search_query("go", now)
    assert "license:mit" in q
    assert "license:apache-2.0" in q


# ---------------------------------------------------------------------------
# _contributor_concentration
# ---------------------------------------------------------------------------


def test_contributor_concentration_empty() -> None:
    assert _contributor_concentration([]) == 1.0


def test_contributor_concentration_single() -> None:
    assert _contributor_concentration([{"contributions": 100}]) == 1.0


def test_contributor_concentration_balanced() -> None:
    contribs = [{"contributions": 50}, {"contributions": 50}]
    assert _contributor_concentration(contribs) == pytest.approx(0.5)


def test_contributor_concentration_skewed() -> None:
    contribs = [{"contributions": 80}, {"contributions": 10}, {"contributions": 10}]
    assert _contributor_concentration(contribs) == pytest.approx(0.8)


def test_contributor_concentration_zero_total() -> None:
    contribs = [{"contributions": 0}, {"contributions": 0}]
    assert _contributor_concentration(contribs) == 1.0


# ---------------------------------------------------------------------------
# _candidate_from_payload
# ---------------------------------------------------------------------------


def test_candidate_from_payload_invalid_missing_fields() -> None:
    result = _candidate_from_payload({"full_name": "owner/repo"})
    assert result is None


def test_candidate_from_payload_valid() -> None:
    payload = {
        "full_name": "owner/repo",
        "url": "https://github.com/owner/repo",
        "stars": 1000,
        "last_pushed": "2025-11-01T00:00:00Z",
        "license": "mit",
        "primary_language": "python",
        "contributor_concentration": 0.5,
        "open_issues": 5,
        "description": "test",
        "readme_excerpt": "# README",
    }
    candidate = _candidate_from_payload(payload)
    assert candidate is not None
    assert candidate.full_name == "owner/repo"


# ---------------------------------------------------------------------------
# scout_candidates (integration with mock transport)
# ---------------------------------------------------------------------------


async def test_scout_candidates_returns_candidates() -> None:
    item = _make_github_item("owner/repo")
    transport = MockGitHubTransport(items=[item])
    http = httpx.AsyncClient(transport=transport)
    cache = InMemoryScoutCache()

    candidates = await scout_candidates(
        "ml-tooling",  # single-language focus → 1 search call
        limit=10,
        http=http,
        cache=cache,
        now=datetime(2025, 11, 1, tzinfo=UTC),
    )
    assert len(candidates) == 1
    assert candidates[0].full_name == "owner/repo"
    assert transport.search_calls == 1
    assert transport.contributor_calls == 1
    assert transport.readme_calls == 1


async def test_scout_candidates_dedupes_by_full_name() -> None:
    item = _make_github_item("owner/repo")
    transport = MockGitHubTransport(items=[item, item])
    http = httpx.AsyncClient(transport=transport)
    cache = InMemoryScoutCache()

    candidates = await scout_candidates(
        "ml-tooling",
        limit=10,
        http=http,
        cache=cache,
        now=datetime(2025, 11, 1, tzinfo=UTC),
    )
    assert len(candidates) == 1


async def test_scout_candidates_cache_hit_skips_enrichment() -> None:
    item = _make_github_item("owner/repo")
    transport = MockGitHubTransport(items=[item])
    http = httpx.AsyncClient(transport=transport)
    cache = InMemoryScoutCache()

    now = datetime(2025, 11, 1, tzinfo=UTC)
    await scout_candidates("ml-tooling", limit=10, http=http, cache=cache, now=now)
    first_contributor_calls = transport.contributor_calls
    first_readme_calls = transport.readme_calls

    # Second call: same full_name is in cache — enrichment should be skipped.
    await scout_candidates("ml-tooling", limit=10, http=http, cache=cache, now=now)
    assert transport.contributor_calls == first_contributor_calls
    assert transport.readme_calls == first_readme_calls


async def test_scout_candidates_multi_language_focus() -> None:
    items = [_make_github_item(f"owner/repo-{i}") for i in range(3)]
    transport = MockGitHubTransport(items=items)
    http = httpx.AsyncClient(transport=transport)
    cache = InMemoryScoutCache()

    candidates = await scout_candidates(
        "developer-tools",  # 3 languages → 3 search calls
        limit=50,
        http=http,
        cache=cache,
        now=datetime(2025, 11, 1, tzinfo=UTC),
    )
    assert transport.search_calls == len(LANGUAGES_BY_FOCUS["developer-tools"])
    # Results are deduped; 3 unique repos, each language search returns 3 repos.
    # After dedup limit=50 → at most 3 distinct repos.
    assert len(candidates) <= 3


async def test_scout_candidates_truncates_readme() -> None:
    long_readme = "x" * 5000
    item = _make_github_item("owner/repo")
    transport = MockGitHubTransport(items=[item], readme=long_readme)
    http = httpx.AsyncClient(transport=transport)
    cache = InMemoryScoutCache()

    candidates = await scout_candidates(
        "ml-tooling",
        limit=10,
        http=http,
        cache=cache,
        now=datetime(2025, 11, 1, tzinfo=UTC),
    )
    assert len(candidates[0].readme_excerpt) <= 2000
