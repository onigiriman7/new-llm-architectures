"""EXPLORATORY: record and disturb reason inside a trained focus model. No training."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import nn

from planspell.focus_blocks import FocusBlocks
from planspell.four_blocks import Letter, Mind
from planspell.four_blocks_loss import Costs, letter_costs
from planspell.paths import RUNS
from sessions.four_blocks.habit_first_runs import RUN_PLANS

BATCH = 32


class Meddler(nn.Module):
    """Intuition, with what it hears from reason changed in one way (or left alone)."""

    def __init__(self, inner: nn.Module, mode: str, texts: int) -> None:
        """Remember the change; texts is how many texts run side by side."""
        super().__init__()
        self.inner, self.mode, self.texts = inner, mode, texts

    def other_text(self, value: torch.Tensor) -> torch.Tensor:
        """Return the same place and tick of another text."""
        return value.roll(len(value) // self.texts, 0)

    def forward(
        self, seen: torch.Tensor, synchrony: torch.Tensor | None, focus: torch.Tensor | None
    ) -> torch.Tensor:
        """Guess the next letter."""
        if synchrony is None or focus is None or self.mode == "silent":
            synchrony = None
        elif self.mode == "synchrony_swapped":
            synchrony = self.other_text(synchrony)
        elif self.mode == "focus_even":
            focus = torch.ones_like(focus)
        elif self.mode == "focus_swapped":
            focus = self.other_text(focus)
        elif self.mode == "attention_swapped":
            seen = self.other_text(seen)
        said: torch.Tensor = self.inner(seen, synchrony, focus)
        return said


class FocusRecorder(FocusBlocks):
    """The same model, keeping what passes between its blocks at every tick."""

    keep = True
    notes: dict[str, list[torch.Tensor]]

    def forward(self, text: torch.Tensor) -> list[Letter]:
        """Clear the notes, then run as usual."""
        self.notes = {}
        return super().forward(text)

    def tick(self, seen: torch.Tensor, mind: Mind) -> tuple[Mind, tuple[torch.Tensor, ...]]:
        """Take a tick, keeping what went in and what reason made of it."""
        heard = mind.push
        moved, rest = super().tick(seen, mind)
        if self.keep:
            synchrony = moved.alpha / torch.sqrt(moved.beta)
            values = {"seen": seen, "synchrony": synchrony, "focus": heard, "stay": rest[2]}
            for name, value in values.items():
                self.notes.setdefault(name, []).append(value.detach())
        return moved, rest

    def by_tick(self, name: str, time: int) -> torch.Tensor:
        """Return one note as ticks, texts, places, size."""
        values = torch.stack(self.notes[name])
        ticks = self.config.ticks
        if not self.config.memory:
            return values.view(ticks, -1, time, *values.shape[2:])
        shaped = values.view(time, ticks, *values.shape[1:])
        return shaped.permute(1, 2, 0, *range(3, shaped.dim()))


def load_focus(name: str, memory: bool | None = None) -> FocusRecorder:
    """Load a trained run; memory may be switched for a test."""
    config = RUN_PLANS[name][0]
    if memory is not None:
        config = replace(config, memory=memory)
    model = FocusRecorder(config)
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    return model.eval()


@torch.no_grad()
def costs_with(model: FocusRecorder, windows: torch.Tensor, mode: str = "normal") -> Costs:
    """Return the cost of every letter, with one change to what intuition hears."""
    inner: Any = model.intuition
    model.keep, parts = False, []
    for text in windows.split(BATCH):
        model.intuition = Meddler(inner, mode, len(text))
        parts.append(letter_costs(model(text), text))
    model.intuition, model.keep = inner, True
    return Costs(*[torch.cat(values) for values in zip(*parts)])
