"""Tests for Pod B static analysis runner."""
from __future__ import annotations

import asyncio
import json

import pytest

from agency.pods.pod_b.static_analysis import (
    _fingerprint,
    _intersects_changed_ranges,
    _map_bandit_severity,
    _map_semgrep_severity,
    _parse_bandit,
    _parse_gosec,
    _parse_semgrep,
    run_static_analyzers,
)
from agency.state import ChangedFile

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_changed_file(
    path: str = "src/app.py",
    language: str = "python",
    changed_line_ranges: list[tuple[int, int]] | None = None,
) -> ChangedFile:
    return ChangedFile(
        path=path,
        language=language,  # type: ignore[arg-type]
        diff_hunks=["@@ -1,3 +1,4 @@\n+import os\n ..."],
        full_content_excerpt="import os\nos.system(cmd)\n",
        changed_line_ranges=changed_line_ranges or [(1, 5)],
    )


_SEMGREP_JSON = {
    "results": [
        {
            "path": "src/app.py",
            "start": {"line": 2},
            "end": {"line": 2},
            "check_id": "python.lang.security.os-system-injection",
            "extra": {
                "severity": "ERROR",
                "message": "OS command injection",
                "lines": "os.system(cmd)",
            },
        }
    ]
}

_BANDIT_JSON = {
    "results": [
        {
            "filename": "src/app.py",
            "line_number": 2,
            "test_id": "B605",
            "issue_severity": "HIGH",
            "issue_text": "Start of a subprocess with a shell",
            "code": "os.system(cmd)",
        }
    ]
}

_GOSEC_JSON = {
    "Issues": [
        {
            "file": "main.go",
            "line": "10",
            "rule_id": "G204",
            "severity": "HIGH",
            "details": "Subprocess launched with variable",
            "code": 'exec.Command(cmd)',
        }
    ]
}

_CHANGED_BY_PATH: dict[str, list[tuple[int, int]]] = {
    "src/app.py": [(1, 5)],
    "main.go": [(8, 15)],
}


# ---------------------------------------------------------------------------
# Severity mappers
# ---------------------------------------------------------------------------


def test_map_semgrep_severity_known() -> None:
    assert _map_semgrep_severity("ERROR") == "high"
    assert _map_semgrep_severity("CRITICAL") == "critical"
    assert _map_semgrep_severity("INFO") == "info"


def test_map_semgrep_severity_unknown_defaults_medium() -> None:
    assert _map_semgrep_severity("WHATEVER") == "medium"


def test_map_bandit_severity_known() -> None:
    assert _map_bandit_severity("HIGH") == "high"
    assert _map_bandit_severity("MEDIUM") == "medium"
    assert _map_bandit_severity("LOW") == "low"


def test_map_bandit_severity_unknown_defaults_info() -> None:
    assert _map_bandit_severity("UNKNOWN") == "info"


# ---------------------------------------------------------------------------
# Parser functions
# ---------------------------------------------------------------------------


def test_parse_semgrep_produces_finding() -> None:
    findings = _parse_semgrep(_SEMGREP_JSON, _CHANGED_BY_PATH)
    assert len(findings) == 1
    f = findings[0]
    assert f.tool == "semgrep"
    assert f.severity == "high"
    assert f.file_path == "src/app.py"
    assert f.line_start == 2


def test_parse_semgrep_filters_outside_changed_ranges() -> None:
    data = {
        "results": [
            {
                "path": "src/app.py",
                "start": {"line": 100},
                "end": {"line": 100},
                "check_id": "some.rule",
                "extra": {"severity": "WARNING", "message": "msg", "lines": "code"},
            }
        ]
    }
    # changed_line_ranges covers 1-5 only
    findings = _parse_semgrep(data, {"src/app.py": [(1, 5)]})
    assert findings == []


def test_parse_bandit_produces_finding() -> None:
    findings = _parse_bandit(_BANDIT_JSON, _CHANGED_BY_PATH)
    assert len(findings) == 1
    f = findings[0]
    assert f.tool == "bandit"
    assert f.severity == "high"
    assert f.rule_id == "bandit.B605"


def test_parse_gosec_produces_finding() -> None:
    findings = _parse_gosec(_GOSEC_JSON, _CHANGED_BY_PATH)
    assert len(findings) == 1
    f = findings[0]
    assert f.tool == "gosec"
    assert f.rule_id == "gosec.G204"
    assert f.line_start == 10


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def test_dedup_semgrep_wins_over_bandit() -> None:
    """Same fingerprint from semgrep + bandit → semgrep wins."""
    # Both parse the same file/line/rule under different tool names.
    # We fake the fingerprints to be equal by crafting matching inputs.
    fp = _fingerprint("bandit.B605", "src/app.py", 2, 2)
    semgrep_data: dict = {
        "results": [
            {
                "path": "src/app.py",
                "start": {"line": 2},
                "end": {"line": 2},
                "check_id": "bandit.B605",  # same rule_id to get same fingerprint
                "extra": {"severity": "ERROR", "message": "from semgrep", "lines": ""},
            }
        ]
    }
    bandit_data: dict = {
        "results": [
            {
                "filename": "src/app.py",
                "line_number": 2,
                "test_id": "B605",
                "issue_severity": "HIGH",
                "issue_text": "from bandit",
                "code": "",
            }
        ]
    }
    changed = {"src/app.py": [(1, 5)]}
    semgrep_findings = _parse_semgrep(semgrep_data, changed)
    bandit_findings = _parse_bandit(bandit_data, changed)
    assert semgrep_findings[0].fingerprint == fp
    assert bandit_findings[0].fingerprint == fp
    # Simulate what run_static_analyzers does
    seen: dict[str, object] = {}
    for f in bandit_findings + semgrep_findings:
        if f.fingerprint not in seen or (  # type: ignore[union-attr]
            f.tool == "semgrep" and seen[f.fingerprint].tool != "semgrep"  # type: ignore[union-attr]
        ):
            seen[f.fingerprint] = f
    result = list(seen.values())
    assert len(result) == 1
    assert result[0].tool == "semgrep"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# _intersects_changed_ranges
# ---------------------------------------------------------------------------


def test_intersects_true_when_overlapping() -> None:
    assert _intersects_changed_ranges(3, 5, [(1, 4)])


def test_intersects_false_when_non_overlapping() -> None:
    assert not _intersects_changed_ranges(10, 15, [(1, 5)])


def test_intersects_false_when_ranges_empty() -> None:
    assert not _intersects_changed_ranges(3, 5, [])


# ---------------------------------------------------------------------------
# run_static_analyzers — subprocess stubbing
# ---------------------------------------------------------------------------


class _FakeProcess:
    """Mimics asyncio.subprocess.Process."""

    def __init__(self, stdout: bytes) -> None:
        self._stdout = stdout

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, b""


async def test_run_static_analyzers_empty_input() -> None:
    findings = await run_static_analyzers([])
    assert findings == []


async def test_run_static_analyzers_parses_semgrep_output(monkeypatch: pytest.MonkeyPatch) -> None:
    stdout = json.dumps(_SEMGREP_JSON).encode()

    async def fake_exec(*args: object, **kwargs: object) -> _FakeProcess:
        return _FakeProcess(stdout)

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    findings = await run_static_analyzers([_make_changed_file()])
    assert any(f.tool == "semgrep" for f in findings)


async def test_run_static_analyzers_tool_not_found_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_exec(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("semgrep not found")

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    findings = await run_static_analyzers([_make_changed_file()])
    assert findings == []


async def test_run_static_analyzers_timeout_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    class _HangingProcess:
        def kill(self) -> None:
            pass

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(9999)
            return b"", b""

    async def fake_exec(*args: object, **kwargs: object) -> _HangingProcess:
        return _HangingProcess()

    async def fake_wait_for(coro: object, timeout: float) -> object:
        raise TimeoutError()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("asyncio.wait_for", fake_wait_for)
    findings = await run_static_analyzers([_make_changed_file()])
    assert findings == []
