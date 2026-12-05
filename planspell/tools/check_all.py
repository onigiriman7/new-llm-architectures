"""Run the coding rules and the tests; exit with an error if anything fails."""

from __future__ import annotations

import pytest

from tools.check_rules import PROJECT, python_files, report


def main() -> None:
    """Check everything."""
    problems = report()
    print("\n".join(problems) or f"Coding rules: {len(python_files())} files pass.")
    options = ["-q", "-p", "no:cacheprovider", "--rootdir", str(PROJECT)]
    failed_tests = pytest.main([*options, str(PROJECT / "tests")])
    raise SystemExit(1 if problems or failed_tests else 0)
