"""Look inside the trained small model. No training. Scored on dev-A; exploratory.

Each row switches one thing off inside the same weights, so rows can be compared, but
they do not show what a model trained without that part would do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from planspell.byte_classes import CLASSES, classify_bytes
from planspell.dataset import load_split
from planspell.four_blocks import Context, FourBlocks, Letter, Mind
from planspell.four_blocks_loss import Costs, letter_costs
from planspell.paths import RUNS
from planspell.run_files import write_json
from sessions.four_blocks.small_run import (
    CONFIG,
    RESULTS,
    THREADS,
    dev_windows,
    with_threshold,
)

THRESHOLDS = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.1]
SHOWN = 3
BATCH = 32


@dataclass(frozen=True)
class Switches:
    """What to switch off."""

    push: bool = True
    change: bool = True
    memory: bool = True  # carry the mind from letter to letter


class Probe(FourBlocks):
    """The same model with parts that can be switched off."""

    switches = Switches()

    def tick(self, seen: torch.Tensor, mind: Mind) -> tuple[Mind, tuple[torch.Tensor, ...]]:
        """Take a tick, then drop what awareness is not allowed to do."""
        mind, rest = super().tick(seen, mind)
        if not self.switches.push:
            mind = mind._replace(push=torch.zeros_like(mind.push))
        if not self.switches.change:
            mind = mind._replace(change=torch.zeros_like(mind.change))
        return mind, rest

    def letter(self, context: Context, place: int, mind: Mind) -> tuple[Mind, Letter]:
        """Think about a letter, starting afresh if memory is off."""
        fresh = mind if self.switches.memory else self.start(len(mind.neurons))
        return super().letter(context, place, fresh)


@torch.no_grad()
def score(model: Probe, windows: torch.Tensor) -> Costs:
    """Return the costs of every letter."""
    parts = []
    for first in range(0, len(windows), BATCH):
        text = windows[first : first + BATCH]
        parts.append(letter_costs(model(text), text))
    return Costs(*[torch.cat(values) for values in zip(*parts)])


def row(costs: Costs) -> dict[str, float]:
    """Return the headline numbers."""
    return {
        "bits": float(costs.answer.mean()),
        "best_tick_bits": float(costs.best.mean()),
        "first_tick_bits": float(costs.first.mean()),
        "ticks": float(costs.ticks.float().mean()),
        "confidence": float(costs.confidence.mean()),
    }


def by_class(costs: Costs, windows: torch.Tensor) -> dict[str, dict[str, float]]:
    """Return bits and ticks for each kind of byte."""
    validation = np.asarray(load_split("val"))
    classes = classify_bytes(validation[: windows.numel()]).reshape(-1, CONFIG.context)[:, 1:]
    table = {}
    for index, name in enumerate(CLASSES):
        here = torch.from_numpy(classes == index)
        table[name] = {
            "share": float(here.float().mean()),
            "bits": float(costs.answer[here].mean()),
            "ticks": float(costs.ticks[here].float().mean()),
        }
    return table


def confidence_bins(costs: Costs) -> list[dict[str, float]]:
    """Return the average bits of letters sorted by confidence, in ten equal groups."""
    order = costs.confidence.flatten().argsort()
    bits, sure = costs.answer.flatten()[order], costs.confidence.flatten()[order]
    return [
        {"confidence": float(a.mean()), "bits": float(b.mean())}
        for a, b in zip(sure.chunk(10), bits.chunk(10))
    ]


def ticks_in_text(costs: Costs, windows: torch.Tensor) -> list[dict[str, Any]]:
    """Return a few texts with the ticks spent on each letter."""
    shown = []
    for text, ticks in zip(windows[:SHOWN], costs.ticks[:SHOWN]):
        letters = bytes(text.tolist()).decode("latin-1")[1:]
        shown.append({"text": letters, "ticks": ticks.int().tolist()})
    return shown


def load_probe(name: str) -> Probe:
    """Load a trained run."""
    model = Probe(CONFIG)
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    return model


def look(name: str, windows: torch.Tensor) -> dict[str, Any]:
    """Run every switch on one model."""
    model = load_probe(name)
    report: dict[str, Any] = {"thresholds": {}, "switches": {}}
    for threshold in THRESHOLDS:
        with_threshold(model, threshold)
        report["thresholds"][str(threshold)] = row(score(model, windows))
    with_threshold(model, CONFIG.threshold)
    cases = {
        "nothing_off": Switches(),
        "push_off": Switches(push=False),
        "change_off": Switches(change=False),
        "awareness_off": Switches(push=False, change=False),
        "memory_off": Switches(memory=False),
    }
    for label, switches in cases.items():
        model.switches = switches
        costs = score(model, windows)
        report["switches"][label] = row(costs)
        print(name, label, report["switches"][label], flush=True)
        if label == "nothing_off":
            report["by_class"] = by_class(costs, windows)
            report["confidence_bins"] = confidence_bins(costs)
            report["examples"] = ticks_in_text(costs, windows)
    return report


def main() -> None:
    """Look inside every finished run."""
    torch.set_num_threads(THREADS)
    windows = dev_windows()
    for name in ("F_small", "F_answer_only"):
        if (RUNS / name / "model.pt").exists():
            write_json(RESULTS / f"look_inside_{name}.json", look(name, windows))
