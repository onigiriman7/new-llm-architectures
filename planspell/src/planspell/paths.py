"""Every folder the project reads from or writes to."""

from __future__ import annotations

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ENWIK8 = PROJECT / "data" / "raw" / "enwik8"
RUNS = PROJECT / "runs"
SESSION_0_RESULTS = PROJECT / "sessions" / "session_0_depth" / "results"
SESSION_1_RESULTS = PROJECT / "sessions" / "session_1_trigger" / "results"
