"""Texts to show the competing-thoughts model, and a record of what its mind did."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from planspell.dataset import load_split
from planspell.four_blocks import LOG2
from planspell.paths import RUNS
from planspell.thought_blocks import Knobs, ThoughtBlocks, ThoughtConfig
from sessions.thoughts.train_thoughts import NAME, blocks

FIRST_BYTE = 1_000_000  # dev-A text from here on is used only for the behaviour tests
BATCH = 32


class Record(NamedTuple):
    """What the mind did: every entry is texts by places (and then thoughts, stage 0 first)."""

    stage: torch.Tensor
    energy: torch.Tensor
    tired: torch.Tensor
    dopamine: torch.Tensor
    ticks: torch.Tensor
    bits: torch.Tensor  # of the answer, for the letter that follows
    entropy: torch.Tensor  # of the answer, in bits
    each_bits: torch.Tensor  # of every candidate
    each_entropy: torch.Tensor


def load_thoughts() -> ThoughtBlocks:
    """Load the trained model."""
    model = ThoughtBlocks(ThoughtConfig())
    model.load_state_dict(torch.load(RUNS / NAME / "model.pt", map_location="cpu"))
    return model.eval()


def dev_pieces(count: int, length: int, seed: int) -> torch.Tensor:
    """Return pieces of dev-A that training never used for scores."""
    text = load_split("val")
    starts = np.random.default_rng(seed).integers(FIRST_BYTE, len(text) - length, size=count)
    return blocks(text, starts, length)


@torch.no_grad()
def watch(model: ThoughtBlocks, text: torch.Tensor, knobs: Knobs | None = None) -> Record:
    """Read texts (one letter more than whole blocks), and keep what happened."""
    parts = []
    for piece in text.split(BATCH):
        steps = model.run(piece[:, :-1], knobs=knobs)[1]
        goal = piece[:, 1:]
        said = torch.stack([s.answer for s in steps], 1)
        each = torch.stack([s.candidates for s in steps], 1)
        place = goal[..., None, None].expand(-1, -1, each.shape[2], 1)
        row = [torch.stack([getattr(s, n) for s in steps], 1) for n in Record._fields[:4]]
        row.append(torch.stack([s.ran.sum(0) for s in steps], 1))
        row.append(-said.gather(2, goal[..., None])[..., 0] / LOG2)
        row.append(-(said.exp() * said).sum(-1) / LOG2)
        row.append(-each.gather(3, place)[..., 0] / LOG2)
        row.append(-(each.exp() * each).sum(-1) / LOG2)
        parts.append(row)
    return Record(*[torch.cat(values) for values in zip(*parts)])


def switches(stage: torch.Tensor) -> torch.Tensor:
    """Return where the stage changed, by texts and places (the first place never did)."""
    changed = torch.zeros_like(stage, dtype=torch.bool)
    changed[:, 1:] = stage[:, 1:] != stage[:, :-1]
    return changed


def run_lengths(stage: torch.Tensor) -> torch.Tensor:
    """Return, for every place, how long its unbroken stretch with the same stage is."""
    result = torch.zeros_like(stage)
    for row, line in enumerate(stage.tolist()):
        begin = 0
        for place in range(1, len(line) + 1):
            if place == len(line) or line[place] != line[begin]:
                result[row, begin:place] = place - begin
                begin = place
    return result


def mean_at(values: torch.Tensor, where: torch.Tensor) -> float:
    """Return the mean of the values at the marked places, or nan if there are none."""
    return float(values[where].float().mean()) if bool(where.any()) else float("nan")


def together(first: torch.Tensor, second: torch.Tensor) -> float:
    """Return the correlation of two equally shaped tensors."""
    return round(float(torch.corrcoef(torch.stack([first.flatten(), second.flatten()]))[0, 1]), 3)


def spliced(length: int, cut: int, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return texts, and the same texts with another text from the cut on."""
    whole, other = dev_pieces(count, length, seed), dev_pieces(count, length, seed + 1)
    mixed = whole.clone()
    mixed[:, cut:] = other[:, cut:]
    return whole, mixed
