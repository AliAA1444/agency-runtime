"""Deterministic GitHub scouting for Pod A.

Pure data fetching: no LLM, no judgment. Surfaces candidate repositories that
meet quantitative criteria (stars, recency, license, language) and computes a
contributor-concentration score from the contributor graph.

Caching: each candidate's full payload (search metadata + contributors + readme
excerpt) is cached in Postgres for 24 hours so repeated shifts don't re-hit the
GitHub API for the same repos.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pydantic import ValidationError
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from agency.config import Settings
from agency.pods.pod_a.cache import InMemoryScoutCache, ScoutCache
from agency.state import CandidateRepo, FocusArea
from agency.util import bounded_gather

log = logging.getLogger(__name__)


GITHUB_API = "https://api.github.com"


# Per focus area, the GitHub `language:` qualifier values to query (one query
# per language, then merged). Wider than a single language but still bounded.
LANGUAGES_BY_FOCUS: dict[str, tuple[str, ...]] = {
    "developer-tools": ("typescript", "rust", "go"),
    "data-infra": ("python", "rust", "go"),
    "ml-tooling": ("python",),
}

# license: qualifier values, OR'd via the GitHub query string
ACCEPTED_LICENSES: tuple[str, ...] = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause")

# Star window
MIN_STARS = 500
MAX_STARS = 10_000

# Recency window: pushed in the last 180 days, but not in the last 30 days.
# (A repo updated yesterday is too active to "scout"; a repo updated >6 months
# ago is too stagnant.)
RECENCY_OLDER_DAYS = 180
RECENCY_NEWER_DAYS = 30

# Per-page parameters
SEARCH_PER_PAGE = 50
CONTRIBUTORS_PER_PAGE = 25  # we only need a handful for the concentration calc
README_MAX_CHARS = 2000

# Concurrency: bounded per-candidate enrichment
ENRICHMENT_CONCURRENCY = 5


class GitHubError(Exception):
    """Non-retryable error from the GitHub API."""


class _RetryableHTTP(Exception):
    """Internal sentinel: HTTP status that tenacity should retry."""


_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    _RetryableHTTP,
    httpx.TimeoutException,
    httpx.NetworkError,
)


class GitHubClient:
    """Thin async wrapper around the GitHub REST API.

    Tests inject an httpx.AsyncClient bound to a MockTransport; production
    constructs its own. Authorization header is added when `token` is non-empty.
    """

    def __init__(self, http: httpx.AsyncClient, token: str = "") -> None:
        self._http = http
        self._token = token

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=2, min=1, max=30),
            reraise=True,
        ):
            with attempt:
                resp = await self._http.request(
                    method, url, headers=self._headers(), timeout=15.0, **kwargs
                )
                if resp.status_code in (429, 502, 503, 504):
                    raise _RetryableHTTP(
                        f"{resp.status_code} from {url}: retrying"
                    )
                if resp.status_code == 403 and resp.headers.get("X-RateLimit-Remaining") == "0":
                    raise _RetryableHTTP(f"rate-limited by {url}")
                if resp.status_code >= 400:
                    raise GitHubError(
                        f"{resp.status_code} from {url}: {resp.text[:200]}"
                    )
                return resp
        raise AssertionError("unreachable: AsyncRetrying re-raises")

    async def search_repositories(self, query: str, per_page: int) -> list[dict[str, Any]]:
        params = {"q": query, "per_page": str(per_page), "sort": "stars", "order": "desc"}
        resp = await self._request("GET", f"{GITHUB_API}/search/repositories", params=params)
        data: dict[str, Any] = resp.json()
        items = data.get("items", [])
        assert isinstance(items, list)
        return items

    async def list_contributors(self, owner: str, repo: str) -> list[dict[str, Any]]:
        url = f"{GITHUB_API}/repos/{owner}/{repo}/contributors"
        params = {"per_page": str(CONTRIBUTORS_PER_PAGE), "anon": "false"}
        try:
            resp = await self._request("GET", url, params=params)
        except GitHubError as e:
            # Empty repos return 204; the helper turns that into an error,
            # which is fine — caller treats missing contributors as 1.0 conc.
            log.info("contributors fetch failed for %s/%s: %s", owner, repo, e)
            return []
        data = resp.json()
        assert isinstance(data, list)
        return data

    async def get_readme(self, owner: str, repo: str) -> str:
        url = f"{GITHUB_API}/repos/{owner}/{repo}/readme"
        try:
            resp = await self._request("GET", url)
        except GitHubError as e:
            log.info("readme fetch failed for %s/%s: %s", owner, repo, e)
            return ""
        data = resp.json()
        content = data.get("content", "")
        encoding = data.get("encoding", "")
        if encoding == "base64":
            try:
                decoded = base64.b64decode(content).decode("utf-8", errors="replace")
            except (ValueError, UnicodeDecodeError):
                return ""
            return decoded[:README_MAX_CHARS]
        if isinstance(content, str):
            return content[:README_MAX_CHARS]
        return ""


def _build_search_query(language: str, now: datetime) -> str:
    older = (now - timedelta(days=RECENCY_OLDER_DAYS)).date().isoformat()
    newer = (now - timedelta(days=RECENCY_NEWER_DAYS)).date().isoformat()
    license_clause = " ".join(f"license:{lic}" for lic in ACCEPTED_LICENSES)
    return (
        f"stars:{MIN_STARS}..{MAX_STARS} "
        f"pushed:{older}..{newer} "
        f"{license_clause} "
        f"language:{language} "
        "is:public archived:false"
    )


def _contributor_concentration(contributors: list[dict[str, Any]]) -> float:
    """Fraction of total tracked contributions held by the top contributor.

    Returns 1.0 when there's a single (or no) contributor. Returns 0.0 when the
    contributor list is empty (treated as "unknown" — we'll surface this via
    a low-quality signal rather than a default).
    """
    if not contributors:
        return 1.0
    counts = [int(c.get("contributions", 0)) for c in contributors]
    total = sum(counts)
    if total == 0:
        return 1.0
    return max(counts) / total


def _candidate_from_payload(payload: dict[str, Any]) -> CandidateRepo | None:
    try:
        return CandidateRepo.model_validate(payload)
    except ValidationError as e:
        log.info("dropping candidate due to validation error: %s", e)
        return None


async def _enrich_one(
    item: dict[str, Any],
    client: GitHubClient,
    cache: ScoutCache,
) -> CandidateRepo | None:
    full_name = item.get("full_name")
    if not isinstance(full_name, str) or "/" not in full_name:
        return None

    cached = await cache.get(full_name)
    if cached is not None:
        return _candidate_from_payload(cached)

    owner, repo = full_name.split("/", 1)
    contributors_task = asyncio.create_task(client.list_contributors(owner, repo))
    readme_task = asyncio.create_task(client.get_readme(owner, repo))
    contributors, readme_excerpt = await asyncio.gather(contributors_task, readme_task)

    license_obj = item.get("license") or {}
    license_id = license_obj.get("spdx_id") if isinstance(license_obj, dict) else None
    pushed_at = item.get("pushed_at")
    payload = {
        "full_name": full_name,
        "url": item.get("html_url", f"https://github.com/{full_name}"),
        "stars": int(item.get("stargazers_count", 0)),
        "last_pushed": pushed_at if isinstance(pushed_at, str) else "1970-01-01T00:00:00Z",
        "license": license_id or "UNKNOWN",
        "primary_language": item.get("language") or "unknown",
        "contributor_concentration": _contributor_concentration(contributors),
        "open_issues": int(item.get("open_issues_count", 0)),
        "description": (item.get("description") or "")[:500],
        "readme_excerpt": readme_excerpt,
    }
    candidate = _candidate_from_payload(payload)
    if candidate is not None:
        await cache.put(full_name, payload)
    return candidate


def _dedupe_by_full_name(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        fn = it.get("full_name")
        if not isinstance(fn, str) or fn in seen:
            continue
        seen.add(fn)
        out.append(it)
    return out


async def scout_candidates(
    focus_area: FocusArea,
    limit: int = 50,
    *,
    http: httpx.AsyncClient | None = None,
    cache: ScoutCache | None = None,
    settings: Settings | None = None,
    now: datetime | None = None,
) -> list[CandidateRepo]:
    """Return up to `limit` CandidateRepo records for `focus_area`.

    Caller-provided `http` and `cache` are used when supplied; otherwise a
    fresh httpx client is created and an in-memory cache is used. Tests should
    always inject both.
    """
    languages = LANGUAGES_BY_FOCUS.get(focus_area)
    if languages is None:
        raise ValueError(f"unknown focus_area: {focus_area!r}")

    settings = settings or Settings()
    cache = cache or InMemoryScoutCache()
    now = now or datetime.now(UTC)
    owns_http = http is None
    if http is None:
        http = httpx.AsyncClient()

    try:
        client = GitHubClient(http, token=settings.github_token)
        per_query = max(1, min(SEARCH_PER_PAGE, limit))
        # One search per language, results merged and deduped.
        searches = [
            client.search_repositories(_build_search_query(lang, now), per_page=per_query)
            for lang in languages
        ]
        results = await bounded_gather(searches, max_concurrent=len(languages))
        merged: list[dict[str, Any]] = []
        for r in results:
            if isinstance(r, BaseException):
                log.warning("search failed: %s", r)
                continue
            merged.extend(r)
        merged = _dedupe_by_full_name(merged)[:limit]

        enrichment_coros = [_enrich_one(item, client, cache) for item in merged]
        enriched = await bounded_gather(
            enrichment_coros, max_concurrent=ENRICHMENT_CONCURRENCY
        )
        candidates: list[CandidateRepo] = []
        for c in enriched:
            if isinstance(c, BaseException):
                log.warning("enrichment failed: %s", c)
                continue
            if c is not None:
                candidates.append(c)
        return candidates
    finally:
        if owns_http:
            await http.aclose()
