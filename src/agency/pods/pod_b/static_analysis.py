"""Static analysis runner for Pod B.

Materialises changed files into a temp directory, runs available static
analysers (semgrep, bandit, gosec) via subprocess, deduplicates findings by
fingerprint, and filters to changed line ranges only.

Pod B NEVER modifies the actual repository. The temp directory is populated
from ChangedFile.full_content_excerpt and discarded after analysis.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import tempfile
from typing import Any

from agency.state import AnalysisTool, ChangedFile, Finding, FindingSeverity

log = logging.getLogger(__name__)

TOOL_TIMEOUT_SECONDS = 60

# Tools to run per language (a tool absent from PATH is silently skipped)
TOOL_FOR_LANG: dict[str, list[AnalysisTool]] = {
    "python": ["semgrep", "bandit"],
    "javascript": ["semgrep"],
    "typescript": ["semgrep"],
    "go": ["semgrep", "gosec"],
}


def _fingerprint(rule_id: str, file_path: str, line_start: int, line_end: int) -> str:
    raw = f"{rule_id}|{file_path}|{line_start}|{line_end}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _intersects_changed_ranges(
    line_start: int, line_end: int, changed_line_ranges: list[tuple[int, int]]
) -> bool:
    return any(line_start <= end and line_end >= start for start, end in changed_line_ranges)


# ---------------------------------------------------------------------------
# Parser functions — one per tool output format
# ---------------------------------------------------------------------------


def _parse_semgrep(data: dict[str, Any], changed_by_path: dict[str, list[tuple[int, int]]]) -> list[Finding]:
    findings: list[Finding] = []
    for result in data.get("results", []):
        path = result.get("path", "")
        start = result.get("start", {}).get("line", 0)
        end = result.get("end", {}).get("line", start)
        ranges = changed_by_path.get(path, [])
        if ranges and not _intersects_changed_ranges(start, end, ranges):
            continue
        rule_id = result.get("check_id", "semgrep.unknown")
        sev_raw = result.get("extra", {}).get("severity", "WARNING").upper()
        severity: FindingSeverity = _map_semgrep_severity(sev_raw)
        message = result.get("extra", {}).get("message", "")[:500]
        snippet = result.get("extra", {}).get("lines", "")[:500]
        findings.append(Finding(
            rule_id=rule_id,
            tool="semgrep",
            severity=severity,
            file_path=path,
            line_start=start,
            line_end=end,
            message=message,
            code_snippet=snippet,
            fingerprint=_fingerprint(rule_id, path, start, end),
        ))
    return findings


_SEMGREP_SEVERITY_MAP: dict[str, FindingSeverity] = {
    "ERROR": "high",
    "WARNING": "medium",
    "INFO": "info",
    "CRITICAL": "critical",
}


def _map_semgrep_severity(raw: str) -> FindingSeverity:
    return _SEMGREP_SEVERITY_MAP.get(raw, "medium")


def _parse_bandit(data: dict[str, Any], changed_by_path: dict[str, list[tuple[int, int]]]) -> list[Finding]:
    findings: list[Finding] = []
    for result in data.get("results", []):
        path = result.get("filename", "")
        line = result.get("line_number", 0)
        ranges = changed_by_path.get(path, [])
        if ranges and not _intersects_changed_ranges(line, line, ranges):
            continue
        rule_id = f"bandit.{result.get('test_id', 'unknown')}"
        sev_raw = result.get("issue_severity", "LOW").upper()
        severity: FindingSeverity = _map_bandit_severity(sev_raw)
        message = result.get("issue_text", "")[:500]
        snippet = result.get("code", "")[:500]
        findings.append(Finding(
            rule_id=rule_id,
            tool="bandit",
            severity=severity,
            file_path=path,
            line_start=line,
            line_end=line,
            message=message,
            code_snippet=snippet,
            fingerprint=_fingerprint(rule_id, path, line, line),
        ))
    return findings


_BANDIT_SEVERITY_MAP: dict[str, FindingSeverity] = {
    "HIGH": "high",
    "MEDIUM": "medium",
    "LOW": "low",
}


def _map_bandit_severity(raw: str) -> FindingSeverity:
    return _BANDIT_SEVERITY_MAP.get(raw, "info")


def _parse_gosec(data: dict[str, Any], changed_by_path: dict[str, list[tuple[int, int]]]) -> list[Finding]:
    findings: list[Finding] = []
    for issue in data.get("Issues", []):
        path = issue.get("file", "")
        line_str = issue.get("line", "0")
        try:
            line = int(line_str.split("-")[0])
        except (ValueError, AttributeError):
            line = 0
        ranges = changed_by_path.get(path, [])
        if ranges and not _intersects_changed_ranges(line, line, ranges):
            continue
        rule_id = f"gosec.{issue.get('rule_id', 'unknown')}"
        sev_raw = issue.get("severity", "LOW").upper()
        severity = _map_bandit_severity(sev_raw)
        message = issue.get("details", "")[:500]
        snippet = issue.get("code", "")[:500]
        findings.append(Finding(
            rule_id=rule_id,
            tool="gosec",
            severity=severity,
            file_path=path,
            line_start=line,
            line_end=line,
            message=message,
            code_snippet=snippet,
            fingerprint=_fingerprint(rule_id, path, line, line),
        ))
    return findings


# ---------------------------------------------------------------------------
# Tool runners
# ---------------------------------------------------------------------------


async def _run_tool(cmd: list[str], cwd: str) -> bytes | None:
    """Run a subprocess command; returns stdout bytes or None on error/timeout."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )
    except FileNotFoundError:
        log.info("static analysis tool %r not found — skipping", cmd[0])
        return None
    except OSError as e:
        log.warning("could not start %r: %s — skipping", cmd[0], e)
        return None

    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=TOOL_TIMEOUT_SECONDS)
    except TimeoutError:
        import contextlib
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        log.warning("tool %r timed out after %ds — skipping", cmd[0], TOOL_TIMEOUT_SECONDS)
        return None
    return stdout


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run_static_analyzers(changed_files: list[ChangedFile]) -> list[Finding]:
    """Run all applicable static analysers on `changed_files`.

    Materialises each file into a temp dir, runs tools, deduplicates by
    fingerprint. Semgrep wins over bandit/gosec on the same fingerprint.
    Returns only findings that overlap with the changed line ranges.
    """
    if not changed_files:
        return []

    changed_by_path: dict[str, list[tuple[int, int]]] = {
        f.path: f.changed_line_ranges for f in changed_files
    }

    # Group files by tool
    tool_files: dict[AnalysisTool, list[ChangedFile]] = {
        "semgrep": [],
        "bandit": [],
        "gosec": [],
    }
    for cf in changed_files:
        for tool in TOOL_FOR_LANG.get(cf.language, []):
            tool_files[tool].append(cf)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write file excerpts to tmpdir
        for cf in changed_files:
            dest = os.path.join(tmpdir, cf.path)
            os.makedirs(os.path.dirname(dest) or tmpdir, exist_ok=True)
            try:
                with open(dest, "w", encoding="utf-8", errors="replace") as fh:
                    fh.write(cf.full_content_excerpt)
            except OSError as e:
                log.warning("could not write %s: %s", cf.path, e)

        raw_findings: list[Finding] = []

        # semgrep
        if tool_files["semgrep"]:
            stdout = await _run_tool(
                ["semgrep", "--json", "--config=auto", "."],
                cwd=tmpdir,
            )
            if stdout:
                try:
                    data = json.loads(stdout)
                    raw_findings.extend(_parse_semgrep(data, changed_by_path))
                except (json.JSONDecodeError, KeyError) as e:
                    log.warning("semgrep JSON parse error: %s", e)

        # bandit
        if tool_files["bandit"]:
            stdout = await _run_tool(
                ["bandit", "-f", "json", "-r", "."],
                cwd=tmpdir,
            )
            if stdout:
                try:
                    data = json.loads(stdout)
                    raw_findings.extend(_parse_bandit(data, changed_by_path))
                except (json.JSONDecodeError, KeyError) as e:
                    log.warning("bandit JSON parse error: %s", e)

        # gosec
        if tool_files["gosec"]:
            stdout = await _run_tool(
                ["gosec", "-fmt=json", "./..."],
                cwd=tmpdir,
            )
            if stdout:
                try:
                    data = json.loads(stdout)
                    raw_findings.extend(_parse_gosec(data, changed_by_path))
                except (json.JSONDecodeError, KeyError) as e:
                    log.warning("gosec JSON parse error: %s", e)

    # Deduplicate: semgrep wins over bandit/gosec on same fingerprint
    seen: dict[str, Finding] = {}
    for finding in raw_findings:
        fp = finding.fingerprint
        if fp not in seen or (finding.tool == "semgrep" and seen[fp].tool != "semgrep"):
            seen[fp] = finding

    return list(seen.values())
