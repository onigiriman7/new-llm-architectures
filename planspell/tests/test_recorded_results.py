"""The code still reproduces every recorded number, and the archived originals are intact."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

import pytest

from planspell.paths import ENWIK8, PROJECT, RUNS, SESSION_0_RESULTS, SESSION_1_RESULTS
from sessions.session_0_depth import analyze
from sessions.session_1_trigger import position_followup, trigger_check

needs_runs = pytest.mark.skipif(
    not (ENWIK8.exists() and (RUNS / "B6_s1" / "dump.npz").exists()), reason="needs data/ and runs/"
)
REPORTS = [
    (analyze.build_report, SESSION_0_RESULTS / "analysis.json"),
    (trigger_check.build_report, SESSION_1_RESULTS / "trigger.json"),
    (position_followup.build_report, SESSION_1_RESULTS / "position_followup.json"),
]


@needs_runs
@pytest.mark.parametrize("build,path", REPORTS, ids=["session0", "trigger", "followup"])
def test_report_is_reproduced(build: Callable[[], dict[str, Any]], path: Path) -> None:
    """Recompute a report and compare every number with the recorded file."""
    assert json.loads(json.dumps(build())) == json.loads(path.read_text())


def test_originals_match_their_fingerprints() -> None:
    """Every file fingerprinted before a run is kept, byte for byte."""
    kept = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (PROJECT / "archive").rglob("*.*")}
    for folder in (SESSION_0_RESULTS, SESSION_1_RESULTS):
        record = (folder / "fingerprints_before_run.txt").read_text()
        recorded = set(re.findall(r"\b[0-9a-f]{64}\b", record))
        assert recorded and recorded <= kept
