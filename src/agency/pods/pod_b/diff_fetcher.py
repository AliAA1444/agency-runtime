"""GitHub diff fetching for Pod B.

Fetches recent commits and their file diffs from a target repo.
Uses the same retry/rate-limit pattern as pod_a/scout.py.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import re
from datetime import datetime
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from agency.state import ChangedFile, SecurityLanguage

log = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"
CONTENT_MAX_BYTES = 4096

_EXTENSION_TO_LANGUAGE: dict[str, SecurityLanguage] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
}


class GitHubError(Exception):
    """Non-retryable error from the GitHub API."""


class _RetryableHTTP(Exception):
    pass


_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    _RetryableHTTP,
    httpx.TimeoutException,
    httpx.NetworkError,
)


class GitHubClient:
    def __init__(self, http: httpx.AsyncClient, token: str = "") -> None:
        self._http = http
        self._token = token

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    async def _request(self, url: str, params: dict[str, str] | None = None) -> Any:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=2, min=1, max=30),
            reraise=True,
        ):
            with attempt:
                resp = await self._http.get(
                    url, headers=self._headers(), params=params, timeout=15.0
                )
                if resp.status_code in (429, 502, 503, 504):
                    raise _RetryableHTTP(f"{resp.status_code} from {url}")
                if resp.status_code == 403 and resp.headers.get("X-RateLimit-Remaining") == "0":
                    raise _RetryableHTTP(f"rate-limited by {url}")
                if resp.status_code >= 400:
                    raise GitHubError(f"{resp.status_code} from {url}: {resp.text[:200]}")
                return resp.json()
        raise AssertionError("unreachable")

    async def list_commits(
        self, owner: str, repo: str, since: datetime, per_page: int
    ) -> list[dict[str, Any]]:
        data = await self._request(
            f"{GITHUB_API}/repos/{owner}/{repo}/commits",
            params={"since": since.isoformat(), "per_page": str(per_page)},
        )
        return data if isinstance(data, list) else []

    async def get_commit(self, owner: str, repo: str, sha: str) -> dict[str, Any]:
        data = await self._request(f"{GITHUB_API}/repos/{owner}/{repo}/commits/{sha}")
        assert isinstance(data, dict)
        return data

    async def get_contents(
        self, owner: str, repo: str, path: str, ref: str
    ) -> tuple[str, str]:
        """Fetch file content. Returns (decoded_text, sha256_of_raw_bytes).

        sha256 is the hex digest of the raw bytes before UTF-8 decoding —
        the same bytes execute.py will fetch when applying the patch later.
        Returns ("", "") if the file cannot be fetched.
        """
        try:
            data = await self._request(
                f"{GITHUB_API}/repos/{owner}/{repo}/contents/{path}",
                params={"ref": ref},
            )
        except GitHubError:
            return "", ""
        assert isinstance(data, dict)
        content = data.get("content", "")
        encoding = data.get("encoding", "base64")
        if encoding == "base64":
            try:
                raw_bytes = base64.b64decode(str(content).replace("\n", ""))
                sha256 = hashlib.sha256(raw_bytes).hexdigest()
                return raw_bytes.decode("utf-8", errors="replace"), sha256
            except Exception:
                return "", ""
        text = str(content)
        return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _detect_language(path: str) -> SecurityLanguage:
    for ext, lang in _EXTENSION_TO_LANGUAGE.items():
        if path.endswith(ext):
            return lang
    return "other"


def _parse_changed_line_ranges(patch: str) -> list[tuple[int, int]]:
    """Extract (start, end) line ranges from a unified-diff patch string."""
    ranges: list[tuple[int, int]] = []
    for match in re.finditer(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", patch):
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        end = start + max(count - 1, 0)
        ranges.append((start, end))
    return ranges


def _split_hunks(patch: str) -> list[str]:
    """Split a unified diff patch into individual @@ ... @@ hunks."""
    if not patch:
        return []
    parts = re.split(r"(?=@@ )", patch)
    return [p.strip() for p in parts if p.strip()]


async def fetch_recent_diffs(
    repo: str,
    since: datetime,
    github_token: str | None,
    *,
    limit: int = 30,
    http: httpx.AsyncClient | None = None,
) -> list[ChangedFile]:
    """Fetch per-file diffs for commits since `since` in `repo` ("owner/name").

    Returns one ChangedFile per unique path across all commits.
    """
    owner, name = repo.split("/", 1)
    token = github_token or ""

    own_client = http is None
    client = http or httpx.AsyncClient()
    gh = GitHubClient(client, token)

    try:
        commits = await gh.list_commits(owner, name, since, per_page=limit)
        if not commits:
            return []

        head_sha: str = commits[0].get("sha", "HEAD")

        # Collect diffs per file path, accumulating hunks from multiple commits
        file_patches: dict[str, list[str]] = {}  # path -> list of patch strings
        for commit_summary in commits:
            sha = commit_summary.get("sha", "")
            if not sha:
                continue
            try:
                commit = await gh.get_commit(owner, name, sha)
            except GitHubError as e:
                log.warning("could not fetch commit %s: %s", sha, e)
                continue
            for file_entry in commit.get("files", []):
                path = file_entry.get("filename", "")
                if not path:
                    continue
                patch = file_entry.get("patch", "")
                if path not in file_patches:
                    file_patches[path] = []
                if patch:
                    file_patches[path].append(patch)

        changed_files: list[ChangedFile] = []
        for path, patches in file_patches.items():
            language = _detect_language(path)
            all_hunks: list[str] = []
            all_ranges: list[tuple[int, int]] = []
            for patch in patches:
                all_hunks.extend(_split_hunks(patch))
                all_ranges.extend(_parse_changed_line_ranges(patch))

            raw_content, content_sha256 = await gh.get_contents(owner, name, path, head_sha)
            excerpt = raw_content[:CONTENT_MAX_BYTES]

            changed_files.append(
                ChangedFile(
                    path=path,
                    language=language,
                    diff_hunks=all_hunks,
                    full_content_excerpt=excerpt,
                    changed_line_ranges=all_ranges,
                    full_content_sha256=content_sha256,
                )
            )
    finally:
        if own_client:
            await client.aclose()

    return changed_files
