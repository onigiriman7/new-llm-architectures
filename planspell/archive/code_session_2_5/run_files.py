"""Read and write the files of one training run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from planspell.paths import RUNS


class ByteScores(NamedTuple):
    """Saved cost and entropy of every validation byte, in bits."""

    cost: np.ndarray
    entropy: np.ndarray


def load_scores(run: str) -> ByteScores:
    """Load the per-byte scores of one run."""
    with np.load(RUNS / run / "dump.npz") as saved:
        return ByteScores(saved["cost"], saved["ent"])


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Write a JSON file, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1))


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file."""
    content: dict[str, Any] = json.loads(path.read_text())
    return content
