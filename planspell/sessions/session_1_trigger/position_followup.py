"""EXPLORATORY, written after seeing the trigger check: is surprise only a proxy for word position?

Position is how many bytes into the word byte t is (0 for a space-like byte, at most 8).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from planspell.byte_classes import is_spacelike
from planspell.dataset import load_split
from planspell.paths import SESSION_1_RESULTS
from planspell.run_files import write_json
from sessions.session_1_trigger.shared import (
    BINS,
    FOUR,
    PICK_SHARE,
    Table,
    build_table,
    fitted_savings,
    quantile_bins,
)

MAX_POSITION = 8


def word_position() -> np.ndarray:
    """Return the position in the word of every validation byte."""
    spacelike = is_spacelike(np.asarray(load_split("val")))
    places = np.arange(len(spacelike))
    last = np.maximum.accumulate(np.where(spacelike, places, -1))
    return np.minimum(places - last, MAX_POSITION)


def capture(codes: np.ndarray, table: Table) -> float:
    """Return the share of dev-B savings in the 20% of bytes a fitted rule picks."""
    values = fitted_savings(codes, int(codes.max()) + 1, table)[table.dev_b]
    savings = table.savings[table.dev_b]
    ties = np.random.default_rng(0).random(len(values))
    picked = np.lexsort((ties, -values))[: int(round(PICK_SHARE * len(values)))]
    return float(savings[picked].sum() / savings.sum())


def check_selector(selector: str, positions: np.ndarray) -> dict[str, Any]:
    """Compare rules with and without position for one selecting model."""
    table = build_table(selector)
    surprise = quantile_bins(table.surprise, table.dev_a)
    uncertainty = quantile_bins(table.uncertainty, table.dev_a)
    placed = uncertainty * (MAX_POSITION + 1) + positions[table.target - 1]
    result: dict[str, Any] = {
        "U": capture(uncertainty, table),
        "U+S": capture(uncertainty * BINS + surprise, table),
        "U+pos": capture(placed, table),
        "U+pos+S": capture(placed * BINS + surprise, table),
    }
    result["S adds to U"] = result["U+S"] / result["U"] - 1
    result["S adds to U+pos"] = result["U+pos+S"] / result["U+pos"] - 1
    savings, bins = table.savings[table.dev_b], uncertainty[table.dev_b]
    result["savings_by_uncertainty_vigintile"] = [
        round(float(savings[bins == index].mean()), 3) for index in range(BINS)
    ]
    return result


def build_report() -> dict[str, Any]:
    """Return the check for every 4-layer seed."""
    positions = word_position()
    return {selector: check_selector(selector, positions) for selector in FOUR}


def main() -> None:
    """Write the follow-up file."""
    write_json(SESSION_1_RESULTS / "position_followup.json", build_report())
