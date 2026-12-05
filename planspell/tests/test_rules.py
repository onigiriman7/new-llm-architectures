"""The coding rules hold, and the checker catches violations."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.check_rules import check_file, report

BAD_LINES = {
    "def f(x):\n    return x\n": "missing type annotations",
    "from os import *\n": "star import",
    "import os, sys\n": "one module per line",
    "value = 1; other = 2\n": "one statement per line",
    "if True: value = 1\n": "one statement per line",
    "def f(x: list = []) -> None:\n    pass\n": "mutable or computed default",
    "def BadName() -> None:\n    pass\n": "not snake_case",
    "try:\n    pass\nexcept Exception:\n    pass\n": "specific exception",
    "def f() -> None:\n    pass\n": "no docstring",
    "import sys\nsys.path.append('x')\n": "only run.py",
}


def test_project_follows_the_rules() -> None:
    """Every file outside the archive passes."""
    assert report() == []


@pytest.mark.parametrize("source,message", BAD_LINES.items())
def test_checker_catches(source: str, message: str, tmp_path: Path) -> None:
    """Each forbidden construct is reported."""
    path = tmp_path / "bad.py"
    path.write_text('"""Doc."""\n' + source)
    assert any(message in problem for _, problem in check_file(path))
