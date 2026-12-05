"""What both session 1 scripts use: the prediction table, binning and the 20% choice.

The choice is made after reading byte t, about byte t+1. Savings on t+1 are the mean cost of the
other 4-layer seeds minus the mean cost of the 6-layer seeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planspell.dataset import CONTEXT, DEV_B_START, VALIDATION_BYTES
from planspell.run_files import load_scores

FOUR = ["B4_s0", "B4_s1", "B4_s2"]
SIX = ["B6_s0", "B6_s1"]
PICK_SHARE = 0.2
BINS = 20


@dataclass
class Table:
    """One row per predicted byte."""

    target: np.ndarray
    surprise: np.ndarray
    uncertainty: np.ndarray
    savings: np.ndarray

    @property
    def dev_a(self) -> np.ndarray:
        """Mark the rows used for fitting."""
        return self.target < DEV_B_START

    @property
    def dev_b(self) -> np.ndarray:
        """Mark the rows used for reporting."""
        return self.target >= DEV_B_START


def build_table(selector: str) -> Table:
    """Pair the selector's signals with savings measured by the other seeds."""
    chosen = load_scores(selector)
    cost, entropy = chosen.cost.astype(np.float64), chosen.entropy.astype(np.float64)
    first, second = (load_scores(run).cost.astype(np.float64) for run in FOUR if run != selector)
    big_first, big_second = (load_scores(run).cost.astype(np.float64) for run in SIX)
    savings = (first + second) / 2 - (big_first + big_second) / 2
    target = np.arange(2, VALIDATION_BYTES)
    target = target[(target - 1) % CONTEXT != 0]  # the first byte of a window has no context
    surprise, uncertainty, saved = cost[target - 1], entropy[target], savings[target]
    known = ~(np.isnan(surprise) | np.isnan(uncertainty) | np.isnan(saved))
    return Table(target[known], surprise[known], uncertainty[known], saved[known])


def quantile_bins(values: np.ndarray, dev_a: np.ndarray) -> np.ndarray:
    """Split values into equal-sized bins whose edges come from dev-A."""
    edges = np.quantile(values[dev_a], np.linspace(0, 1, BINS + 1)[1:-1])
    return np.searchsorted(edges, values)


def fitted_savings(codes: np.ndarray, size: int, table: Table) -> np.ndarray:
    """Predict the savings of each row as its bin's mean on dev-A."""
    dev_a = table.dev_a
    counts = np.bincount(codes[dev_a], minlength=size)
    totals = np.bincount(codes[dev_a], table.savings[dev_a], minlength=size)
    overall = table.savings[dev_a].mean()
    means = np.where(counts > 0, totals / np.maximum(counts, 1), overall)
    return np.asarray(means[codes])
