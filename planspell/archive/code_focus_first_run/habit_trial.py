"""Short trial: can intuition alone learn to read? Four versions of the base, 1100 steps each.

Rule set before running: use the version with the fewest additions whose dev-A bits are within 0.15
of the plain model's 2.67 on the same bytes. If none is, report that and stop before the long run.
One seed. Same data, steps and learning rates as the plain reference.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional

from planspell.dataset import load_split
from planspell.focus_blocks import FocusBlocks, FocusConfig
from planspell.run_files import write_json
from sessions.four_blocks.small_run import (
    CONFIG,
    RATE,
    RESULTS,
    STEPS,
    THREADS,
    dev_windows,
    rate_at,
    sample,
)

BASE = FocusConfig(context=CONFIG.context, pick=True)
VERSIONS = {
    "as_before": replace(BASE, shortcut=False, small_start=False),
    "small_start": replace(BASE, shortcut=False, small_start=True),
    "shortcut": replace(BASE, shortcut=True, small_start=False),
    "both": replace(BASE, shortcut=True, small_start=True),
}


def habit_loss(model: FocusBlocks, text: torch.Tensor) -> torch.Tensor:
    """Return the cost of intuition alone, in nats."""
    said = model.habits(text)[:, :-1].flatten(0, 1)
    return functional.nll_loss(said, text[:, 1:].flatten())


def train_version(config: FocusConfig) -> float:
    """Train intuition alone and return its dev-A bits."""
    torch.manual_seed(0)
    model, rng, text = FocusBlocks(config), np.random.default_rng(0), load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    for step in range(STEPS):
        optimizer.param_groups[0]["lr"] = rate_at(step)
        loss = habit_loss(model, sample(text, rng))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    with torch.no_grad():
        return float(habit_loss(model, dev_windows())) / math.log(2)


def main() -> None:
    """Train every version."""
    torch.set_num_threads(THREADS)
    result = {}
    for name, config in VERSIONS.items():
        result[name] = train_version(config)
        print(name, round(result[name], 3), flush=True)
    write_json(RESULTS / "habit_trial.json", result)
