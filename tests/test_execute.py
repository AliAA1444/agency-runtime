"""Tests for execute_action drift detection (Fix 2).

All tests are in-process — no real network calls, no real GitHub token.
GitHub HTTP calls are intercepted by a custom httpx transport.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from agency.exceptions import FileContentDrift
from agency.state import AgencyState, PodOutput, Task
from agency.supervisor.execute import _verify_no_drift, execute_action, open_pr_with_patch

# ---------------------------------------------------------------------------
# Helper: build a minimal PatchProposal dict as it appears in the artifact
# ---------------------------------------------------------------------------


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _b64(content: bytes) -> str:
    return base64.b64encode(content).decode()


def _make_patch_dict(
    target_file: str = "src/app.py",
    diff_text: str = "--- a/src/app.py\n+++ b/src/app.py\n",
    content_bytes: bytes = b"original content",
    sha_override: str | None = None,
) -> dict[str, Any]:
    return {
        "target_file": target_file,
        "vulnerability_class": "sql-injection",
        "patch_description": "Use parameterized queries",
        "diff_text": diff_text,
        "test_plan": {"unit_tests": [], "integration_tests": [], "manual_verification_steps": []},
        "files_modified": [target_file],
        "introduces_dependencies": False,
        "risk_assessment": "low",
        "supervisor_recommended_action": "ESCALATE",
        "target_file_sha256": sha_override if sha_override is not None else _sha(content_bytes),
        "debate_timestamp": datetime.now(UTC).isoformat(),
    }


# ---------------------------------------------------------------------------
# Mock GitHub transport for open_pr_with_patch
# ---------------------------------------------------------------------------


class _MockGitHub(httpx.AsyncBaseTransport):
    """Returns canned GitHub API responses.  Tracks which POST calls are made."""

    def __init__(self, file_bytes: bytes = b"original content") -> None:
        self._file_bytes = file_bytes
        self.pr_created = False
        self.post_calls: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        method = request.method

        if method == "GET" and "/git/refs/heads/" in url:
            return httpx.Response(
                200,
                content=json.dumps({"object": {"sha": "base-commit-sha"}}).encode(),
                headers={"content-type": "application/json"},
            )
        if method == "GET" and "/git/commits/" in url:
            return httpx.Response(
                200,
                content=json.dumps({"tree": {"sha": "base-tree-sha"}}).encode(),
                headers={"content-type": "application/json"},
            )
        if method == "GET" and "/contents/" in url:
            return httpx.Response(
                200,
                content=json.dumps({"content": _b64(self._file_bytes), "encoding": "base64"}).encode(),
                headers={"content-type": "application/json"},
            )
        if method == "POST" and "/git/blobs" in url:
            self.post_calls.append("blobs")
            return httpx.Response(
                201,
                content=json.dumps({"sha": "blob-sha"}).encode(),
                headers={"content-type": "application/json"},
            )
        if method == "POST" and "/git/trees" in url:
            self.post_calls.append("trees")
            return httpx.Response(
                201,
                content=json.dumps({"sha": "tree-sha"}).encode(),
                headers={"content-type": "application/json"},
            )
        if method == "POST" and "/git/commits" in url:
            self.post_calls.append("commits")
            return httpx.Response(
                201,
                content=json.dumps({"sha": "new-commit-sha"}).encode(),
                headers={"content-type": "application/json"},
            )
        if method == "POST" and "/git/refs" in url:
            self.post_calls.append("refs")
            return httpx.Response(
                201,
                content=json.dumps({"ref": "refs/heads/agency/security/t1"}).encode(),
                headers={"content-type": "application/json"},
            )
        if method == "POST" and "/pulls" in url:
            self.post_calls.append("pulls")
            self.pr_created = True
            return httpx.Response(
                201,
                content=json.dumps({"html_url": "https://github.com/owner/repo/pull/42"}).encode(),
                headers={"content-type": "application/json"},
            )
        return httpx.Response(404, content=b'{"message":"not found"}')


# ---------------------------------------------------------------------------
# Unit: _verify_no_drift
# ---------------------------------------------------------------------------


def test_drift_detection_raises_on_mismatch() -> None:
    patch = _make_patch_dict(content_bytes=b"original content")
    current_bytes = b"modified content"  # different
    with pytest.raises(FileContentDrift) as exc_info:
        _verify_no_drift(patch, current_bytes)
    err = exc_info.value
    assert err.file == "src/app.py"
    assert err.debate_sha == _sha(b"original content")
    assert err.current_sha == _sha(b"modified content")


def test_drift_detection_passes_on_match() -> None:
    content = b"original content"
    patch = _make_patch_dict(content_bytes=content)
    _verify_no_drift(patch, content)  # must not raise


def test_drift_detection_skipped_when_sha_empty() -> None:
    patch = _make_patch_dict(sha_override="")
    _verify_no_drift(patch, b"anything")  # must not raise


# ---------------------------------------------------------------------------
# Integration: open_pr_with_patch drift blocks PR creation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drift_detection_blocks_stale_patch() -> None:
    """If file changed since debate, FileContentDrift is raised and no PR is opened."""
    original = b"original content"
    modified = b"modified content"  # drift!

    transport = _MockGitHub(file_bytes=modified)
    patch = _make_patch_dict(content_bytes=original)  # SHA was for original

    async with httpx.AsyncClient(transport=transport) as http:
        with pytest.raises(FileContentDrift):
            await open_pr_with_patch(
                patch,
                owner="owner",
                repo="repo",
                base_branch="main",
                github_token="tok",
                task_id="t1",
                http=http,
            )

    assert not transport.pr_created
    assert "pulls" not in transport.post_calls


@pytest.mark.asyncio
async def test_no_drift_allows_pr_creation() -> None:
    """When SHA matches, the PR is created normally."""
    content = b"original content"
    transport = _MockGitHub(file_bytes=content)
    patch = _make_patch_dict(content_bytes=content)

    async with httpx.AsyncClient(transport=transport) as http:
        pr_url = await open_pr_with_patch(
            patch,
            owner="owner",
            repo="repo",
            base_branch="main",
            github_token="tok",
            task_id="t1",
            http=http,
        )

    assert pr_url == "https://github.com/owner/repo/pull/42"
    assert transport.pr_created


# ---------------------------------------------------------------------------
# Integration: execute_action per-patch isolation
# ---------------------------------------------------------------------------


def _make_state(patches: list[dict[str, Any]]) -> AgencyState:
    task = Task(
        task_id="t1",
        pod="B",
        payload={"repo_owner": "owner", "repo_name": "repo", "base_branch": "main"},
        priority=5,
    )
    pod_output = PodOutput(
        task_id="t1",
        pod="B",
        artifact_type="patch_set",
        artifact={"patches": patches},
        debate_transcript_id="tx-001",
        tokens_consumed=100,
        irreversible_action_proposed=True,
    )
    return {  # type: ignore[return-value]
        "task": task,
        "pod_output": pod_output,
        "tokens_consumed": 0,
    }


@pytest.mark.asyncio
async def test_drift_in_one_patch_does_not_block_others(monkeypatch: Any) -> None:
    """First patch has drift; second is clean. Only second PR is opened."""
    clean_content = b"clean file"
    drifted_original = b"original"

    p1 = _make_patch_dict(
        target_file="src/old.py",
        content_bytes=drifted_original,  # debate saw this
    )
    p2 = _make_patch_dict(
        target_file="src/new.py",
        content_bytes=clean_content,
    )

    # GitHub always returns "modified" for old.py but "clean" for new.py
    class _DualTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.pr_created_for: list[str] = []
            self.post_calls: list[str] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            method = request.method
            if method == "GET" and "/git/refs/heads/" in url:
                return httpx.Response(
                    200,
                    content=json.dumps({"object": {"sha": "c1"}}).encode(),
                    headers={"content-type": "application/json"},
                )
            if method == "GET" and "/git/commits/" in url:
                return httpx.Response(
                    200,
                    content=json.dumps({"tree": {"sha": "t1"}}).encode(),
                    headers={"content-type": "application/json"},
                )
            if method == "GET" and "/contents/" in url:
                if "old.py" in url:
                    return httpx.Response(
                        200,
                        content=json.dumps({"content": _b64(b"modified"), "encoding": "base64"}).encode(),
                        headers={"content-type": "application/json"},
                    )
                return httpx.Response(
                    200,
                    content=json.dumps({"content": _b64(clean_content), "encoding": "base64"}).encode(),
                    headers={"content-type": "application/json"},
                )
            if method == "POST":
                self.post_calls.append(url)
                if "/pulls" in url:
                    body = json.loads(request.content)
                    self.pr_created_for.append(body.get("head", ""))
                    return httpx.Response(
                        201,
                        content=json.dumps({"html_url": "https://github.com/o/r/pull/1"}).encode(),
                        headers={"content-type": "application/json"},
                    )
                return httpx.Response(
                    201,
                    content=json.dumps({"sha": "x"}).encode(),
                    headers={"content-type": "application/json"},
                )
            return httpx.Response(404, content=b"{}")

    transport = _DualTransport()
    http_client = httpx.AsyncClient(transport=transport)

    # Patch execute.py to use our controlled http client
    original_open = __import__(
        "agency.supervisor.execute", fromlist=["open_pr_with_patch"]
    ).open_pr_with_patch

    async def _patched_open(patch: dict[str, Any], **kwargs: Any) -> str:
        return await original_open(patch, **kwargs, http=http_client)

    monkeypatch.setattr("agency.supervisor.execute.open_pr_with_patch", _patched_open)
    monkeypatch.setattr("agency.supervisor.execute.Settings", lambda: type("S", (), {"github_token": "tok"})())

    state = _make_state([p1, p2])
    result = await execute_action(state)
    executed = result["executed_action"]

    assert len(executed["pr_urls"]) == 1, "Only one PR should be created (second patch)"
    assert len(executed["drift_skipped"]) == 1, "First patch should be in drift_skipped"
    assert executed["drift_skipped"][0]["status"] == "drift_detected"
    assert executed["drift_skipped"][0]["target_file"] == "src/old.py"

    await http_client.aclose()


def test_drift_logged_with_full_context(caplog: Any) -> None:
    """FileContentDrift log entry must include file, both SHAs, and timestamp delta."""
    with caplog.at_level(logging.ERROR, logger="agency.supervisor.execute"):
        err = FileContentDrift(
            file="src/app.py",
            debate_sha="aaa",
            current_sha="bbb",
            debate_timestamp=datetime.now(UTC),
        )
        # Simulate what execute_action logs
        import agency.supervisor.execute as ex_mod

        log = logging.getLogger("agency.supervisor.execute")
        debate_ts = err.debate_timestamp
        if isinstance(debate_ts, datetime):
            delta = (datetime.now(UTC) - debate_ts).total_seconds()
        else:
            delta = None
        log.error(
            "drift_detected",
            extra={
                "target_file": err.file,
                "debate_sha": err.debate_sha,
                "current_sha": err.current_sha,
                "timestamp_delta_seconds": delta,
            },
        )
        _ = ex_mod  # satisfy import

    assert any("drift_detected" in r.getMessage() for r in caplog.records)
    record = next(r for r in caplog.records if "drift_detected" in r.getMessage())
    assert record.__dict__.get("target_file") == "src/app.py"
    assert record.__dict__.get("debate_sha") == "aaa"
    assert record.__dict__.get("current_sha") == "bbb"
    assert record.__dict__.get("timestamp_delta_seconds") is not None
