"""Session 1: which signal best finds the bytes where extra depth pays? No training.

Every rule picks the top 20% of dev-B bytes. The main question, fixed in advance, is how much
surprise adds to uncertainty when both are fitted in the same way (bar: 5%). Intervals resample
512-byte windows with the rules held fixed, so they cover the text and not retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from planspell.byte_classes import CLASSES, classify_bytes
from planspell.dataset import CONTEXT, load_split
from planspell.paths import SESSION_1_RESULTS
from planspell.run_files import write_json
from sessions.session_1_trigger.shared import (
    BINS,
    PICK_SHARE,
    Table,
    build_table,
    fitted_savings,
    quantile_bins,
)

SELECTOR = "B4_s2"
RESAMPLES = 1000


@dataclass
class Windows:
    """Savings added up per 512-byte window, and the resampled sets of windows."""

    index: np.ndarray
    totals: np.ndarray
    resamples: list[np.ndarray]

    def interval(self, statistic: Callable[[np.ndarray], float]) -> list[float]:
        """Return the 95% interval of a statistic of the resampled windows."""
        values = [statistic(sample) for sample in self.resamples]
        return [float(edge) for edge in np.percentile(values, [2.5, 97.5])]

    def add_up(self, picked: np.ndarray, savings: np.ndarray) -> np.ndarray:
        """Return the picked savings of each window."""
        return np.bincount(self.index[picked], savings[picked], minlength=len(self.totals))


def make_rules(table: Table) -> dict[str, np.ndarray]:
    """Return one score per row for every rule."""
    surprise = quantile_bins(table.surprise, table.dev_a)
    uncertainty = quantile_bins(table.uncertainty, table.dev_a)
    return {
        "uncertainty": table.uncertainty,
        "surprise": table.surprise,
        "uncertainty_fitted": fitted_savings(uncertainty, BINS, table),
        "surprise_fitted": fitted_savings(surprise, BINS, table),
        "both_fitted": fitted_savings(uncertainty * BINS + surprise, BINS * BINS, table),
    }


def pick_bytes(
    rules: dict[str, np.ndarray], table: Table, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Mark the 20% of dev-B bytes that each rule picks."""
    size = int(table.dev_b.sum())
    count = int(round(PICK_SHARE * size))
    ties = rng.random(size)
    picks: dict[str, np.ndarray] = {}
    for name, values in rules.items():
        picks[name] = np.zeros(size, dtype=bool)
        picks[name][np.lexsort((ties, -values[table.dev_b]))[:count]] = True
    picks["random"] = np.zeros(size, dtype=bool)
    picks["random"][rng.permutation(size)[:count]] = True
    return picks


def make_windows(table: Table, rng: np.random.Generator) -> Windows:
    """Group dev-B rows into windows and draw the resamples."""
    index = (table.target[table.dev_b] - 1) // CONTEXT
    index = index - index.min()
    number = int(index.max()) + 1
    totals = np.bincount(index, table.savings[table.dev_b], minlength=number)
    return Windows(index, totals, [rng.integers(0, number, number) for _ in range(RESAMPLES)])


def describe_rules(picks: dict[str, np.ndarray], table: Table, windows: Windows) -> dict[str, Any]:
    """Return how much of the savings each rule captures, and what it picks."""
    savings = table.savings[table.dev_b]
    classes = classify_bytes(np.asarray(load_split("val")))[table.target[table.dev_b]]
    described: dict[str, Any] = {}
    for name, picked in picks.items():
        per_window = windows.add_up(picked, savings)
        share = _share_of(per_window, windows.totals)
        described[name] = {
            "capture": float(savings[picked].sum() / savings.sum()),
            "ci95": windows.interval(share),
            "bits_saved_per_picked_byte": float(savings[picked].mean()),
            "picked_classes": {
                label: float(np.mean(classes[picked] == i)) for i, label in enumerate(CLASSES)
            },
        }
    return described


def _share_of(part: np.ndarray, whole: np.ndarray) -> Callable[[np.ndarray], float]:
    """Build a function giving part/whole over a resampled set of windows."""

    def share(sample: np.ndarray) -> float:
        """Return the share for one resample."""
        return float(part[sample].sum() / whole[sample].sum())

    return share


def relative_gain(
    names: tuple[str, str],
    rules: dict[str, Any],
    picks: dict[str, np.ndarray],
    table: Table,
    windows: Windows,
) -> dict[str, Any]:
    """Return how much more the first rule captures than the second."""
    savings = table.savings[table.dev_b]
    better, base = names
    share = _share_of(
        windows.add_up(picks[better], savings), windows.add_up(picks[base], savings)
    )
    interval = windows.interval(lambda sample: share(sample) - 1)
    return {"gain": rules[better]["capture"] / rules[base]["capture"] - 1, "ci95": interval}


def build_report() -> dict[str, Any]:
    """Return every number of the trigger check."""
    table = build_table(SELECTOR)
    rng = np.random.default_rng(0)
    picks = pick_bytes(make_rules(table), table, rng)
    windows = make_windows(table, rng)
    rules = describe_rules(picks, table, windows)
    surprise, uncertainty = table.surprise[table.dev_b], table.uncertainty[table.dev_b]
    count = int(picks["surprise"].sum())
    shared = int((picks["surprise"] & picks["uncertainty"]).sum())
    main_pair, raw_pair = ("both_fitted", "uncertainty_fitted"), ("both_fitted", "uncertainty")
    return {
        "n_devB": int(table.dev_b.sum()),
        "n_picked": count,
        "mean_savings": float(table.savings[table.dev_b].mean()),
        "rules": rules,
        "PRIMARY_surprise_adds": relative_gain(main_pair, rules, picks, table, windows),
        "both_vs_raw_uncertainty": relative_gain(raw_pair, rules, picks, table, windows),
        "corr_surprise_uncertainty": float(np.corrcoef(surprise, uncertainty)[0, 1]),
        "overlap_surprise_uncertainty": float(shared / count),
    }


def main() -> None:
    """Write the trigger check file."""
    write_json(SESSION_1_RESULTS / "trigger.json", build_report())
