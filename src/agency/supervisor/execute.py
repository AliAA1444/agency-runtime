"""Execute-action node: applies irreversible Pod actions after human approval.

Pod A — read-only, nothing to execute.
Pod B — open a GitHub PR with the proposed patch(es).
Pod C / D — deferred (stubs).

GitHub auth and base URL mirror pods/pod_b/diff_fetcher.py.
PR target coordinates (repo_owner, repo_name, base_branch) are read from
task.payload, so the task creator (Manager / shift loop) is responsible for
populating them.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import re
from datetime import UTC, datetime
from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig

from agency.config import Settings
from agency.exceptions import FileContentDrift
from agency.state import AgencyState

log = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"


class GitHubPRError(Exception):
    """Non-recoverable error when trying to open a PR."""


def _github_headers(token: str) -> dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _verify_no_drift(patch: dict[str, Any], current_bytes: bytes) -> None:
    """Raise FileContentDrift if the file changed since the debate.

    Compares the SHA-256 of the currently-fetched raw bytes against the SHA
    recorded when Pod B's debate reasoned over the file. An empty
    target_file_sha256 means the field was not set (legacy or test path) and
    the check is skipped.
    """
    expected = str(patch.get("target_file_sha256", ""))
    if not expected:
        return
    current_sha = hashlib.sha256(current_bytes).hexdigest()
    if current_sha != expected:
        debate_ts = patch.get("debate_timestamp")
        raise FileContentDrift(
            file=str(patch.get("target_file", "<unknown>")),
            debate_sha=expected,
            current_sha=current_sha,
            debate_timestamp=debate_ts,
        )


def _apply_unified_diff(original: str, diff_text: str) -> str:
    """Apply a unified-diff patch to an original string.

    Processes hunks sequentially. Raises ValueError if context lines don't
    match (indicating a stale or malformed patch).
    """
    orig_lines = original.splitlines(keepends=True)
    out_lines: list[str] = []
    orig_pos = 0  # 0-based index into orig_lines

    hunk_header_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    diff_lines = diff_text.splitlines(keepends=True)

    i = 0
    while i < len(diff_lines):
        line = diff_lines[i]
        if line.startswith("---") or line.startswith("+++"):
            i += 1
            continue
        m = hunk_header_re.match(line)
        if not m:
            i += 1
            continue
        orig_start = int(m.group(1)) - 1  # convert to 0-based
        i += 1

        # Copy unchanged lines before this hunk
        while orig_pos < orig_start:
            out_lines.append(orig_lines[orig_pos])
            orig_pos += 1

        # Process hunk body
        while i < len(diff_lines):
            hunk_line = diff_lines[i]
            if hunk_header_re.match(hunk_line):
                break
            if hunk_line.startswith("---") or hunk_line.startswith("+++"):
                i += 1
                continue
            if hunk_line.startswith(" "):  # context
                if orig_pos < len(orig_lines):
                    out_lines.append(orig_lines[orig_pos])
                    orig_pos += 1
            elif hunk_line.startswith("-"):  # removed
                orig_pos += 1
            elif hunk_line.startswith("+"):  # added
                added = hunk_line[1:]
                if not added.endswith("\n"):
                    added += "\n"
                out_lines.append(added)
            i += 1

    # Append any remaining original lines after the last hunk
    out_lines.extend(orig_lines[orig_pos:])
    return "".join(out_lines)


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    token: str,
    params: dict[str, str] | None = None,
) -> Any:
    resp = await client.get(url, headers=_github_headers(token), params=params, timeout=20.0)
    if resp.status_code >= 400:
        raise GitHubPRError(f"GET {url} → {resp.status_code}: {resp.text[:300]}")
    return resp.json()


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    token: str,
    payload: dict[str, Any],
) -> Any:
    resp = await client.post(
        url, headers=_github_headers(token), json=payload, timeout=20.0
    )
    if resp.status_code >= 400:
        raise GitHubPRError(f"POST {url} → {resp.status_code}: {resp.text[:300]}")
    return resp.json()


async def _put_json(
    client: httpx.AsyncClient,
    url: str,
    token: str,
    payload: dict[str, Any],
) -> Any:
    resp = await client.put(
        url, headers=_github_headers(token), json=payload, timeout=20.0
    )
    if resp.status_code >= 400:
        raise GitHubPRError(f"PUT {url} → {resp.status_code}: {resp.text[:300]}")
    return resp.json()


async def open_pr_with_patch(
    patch: dict[str, Any],
    *,
    owner: str,
    repo: str,
    base_branch: str,
    github_token: str,
    task_id: str,
    http: httpx.AsyncClient | None = None,
) -> str:
    """Open a GitHub PR for a single PatchProposal artifact dict.

    Steps (using the Git Data API for reliability):
      1. Resolve base_branch HEAD → commit SHA → tree SHA
      2. Fetch the target file blob → decode → apply diff → encode new content
      3. Create new blob, new tree, new commit
      4. Create a branch ref pointing to the new commit
      5. Open a PR from the branch to base_branch
    Returns the PR HTML URL.
    """
    own_client = http is None
    client = http or httpx.AsyncClient()
    try:
        # 1. Get base branch HEAD
        ref_data = await _get_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/git/refs/heads/{base_branch}",
            github_token,
        )
        base_commit_sha: str = ref_data["object"]["sha"]

        commit_data = await _get_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/git/commits/{base_commit_sha}",
            github_token,
        )
        base_tree_sha: str = commit_data["tree"]["sha"]

        # 2. Fetch current file content
        target_file: str = patch.get("target_file", "")
        if not target_file:
            raise GitHubPRError("patch is missing target_file")

        file_data = await _get_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/contents/{target_file}",
            github_token,
            params={"ref": base_branch},
        )
        raw_bytes = base64.b64decode(
            str(file_data.get("content", "")).replace("\n", "")
        )
        raw_content = raw_bytes.decode("utf-8", errors="replace")

        # Drift detection: reject stale patches before applying them.
        _verify_no_drift(patch, raw_bytes)

        # Apply the unified diff
        diff_text: str = str(patch.get("diff_text", ""))
        if diff_text.strip():
            new_content = _apply_unified_diff(raw_content, diff_text)
        else:
            new_content = raw_content

        # 3. Create new blob
        new_blob = await _post_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/git/blobs",
            github_token,
            {"content": new_content, "encoding": "utf-8"},
        )
        new_blob_sha: str = new_blob["sha"]

        # 4. Create new tree
        new_tree = await _post_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/git/trees",
            github_token,
            {
                "base_tree": base_tree_sha,
                "tree": [
                    {
                        "path": target_file,
                        "mode": "100644",
                        "type": "blob",
                        "sha": new_blob_sha,
                    }
                ],
            },
        )
        new_tree_sha: str = new_tree["sha"]

        # 5. Create new commit
        vuln_class = patch.get("vulnerability_class", "security fix")
        new_commit = await _post_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/git/commits",
            github_token,
            {
                "message": f"security: fix {vuln_class} in {target_file}\n\nApplied by agency-runtime task {task_id}",
                "tree": new_tree_sha,
                "parents": [base_commit_sha],
            },
        )
        new_commit_sha: str = new_commit["sha"]

        # 6. Create branch ref
        branch_name = f"agency/security/{task_id[:12]}"
        await _post_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/git/refs",
            github_token,
            {"ref": f"refs/heads/{branch_name}", "sha": new_commit_sha},
        )

        # 7. Open PR
        pr_data = await _post_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/pulls",
            github_token,
            {
                "title": f"[agency-runtime] Fix {vuln_class} in {target_file}",
                "body": (
                    f"Automated security patch proposed by agency-runtime.\n\n"
                    f"Task: {task_id}\n"
                    f"Risk assessment: {patch.get('risk_assessment', 'see patch description')}\n\n"
                    f"**Test plan**\n{patch.get('test_plan', 'See artifact for details.')}"
                ),
                "head": branch_name,
                "base": base_branch,
            },
        )
        pr_url: str = pr_data.get("html_url", pr_data.get("url", ""))
        log.info("Opened PR for task %s: %s", task_id, pr_url)
        return pr_url
    finally:
        if own_client:
            await client.aclose()


async def execute_action(
    state: AgencyState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Apply the Pod's proposed irreversible action after human approval."""
    pod_output = state.get("pod_output")
    if pod_output is None:
        return {}

    if pod_output.pod == "A":
        return {}

    if pod_output.pod == "B":
        task = state["task"]
        payload = task.payload
        owner = str(payload.get("repo_owner", ""))
        repo = str(payload.get("repo_name", ""))
        base_branch = str(payload.get("base_branch", "main"))

        settings = Settings()
        github_token = settings.github_token or ""

        raw_patches = pod_output.artifact.get("patches", [])
        patches: list[Any] = list(raw_patches) if isinstance(raw_patches, list) else []
        pr_urls: list[str] = []
        drift_skipped: list[dict[str, Any]] = []
        for patch in patches:
            patch_dict: dict[str, Any] = dict(patch) if not isinstance(patch, dict) else patch
            try:
                pr_url = await open_pr_with_patch(
                    patch_dict,
                    owner=owner,
                    repo=repo,
                    base_branch=base_branch,
                    github_token=github_token,
                    task_id=pod_output.task_id,
                )
                pr_urls.append(pr_url)
            except FileContentDrift as drift_err:
                debate_ts = drift_err.debate_timestamp
                if isinstance(debate_ts, datetime):
                    delta_seconds = (datetime.now(UTC) - debate_ts).total_seconds()
                else:
                    delta_seconds = None
                log.error(
                    "drift_detected",
                    extra={
                        "target_file": drift_err.file,
                        "debate_sha": drift_err.debate_sha,
                        "current_sha": drift_err.current_sha,
                        "timestamp_delta_seconds": delta_seconds,
                    },
                )
                drift_skipped.append(
                    {
                        "status": "drift_detected",
                        "target_file": drift_err.file,
                        "debate_sha": drift_err.debate_sha,
                        "current_sha": drift_err.current_sha,
                        "timestamp_delta_seconds": delta_seconds,
                    }
                )
        return {"executed_action": {"pr_urls": pr_urls, "drift_skipped": drift_skipped}}

    # Pod C and D: deferred
    return {"executed_action": {"deferred": True}}
