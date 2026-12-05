"""EXPLORATORY: record what every block did while a trained model read text. No training."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
from torch import nn

from planspell.four_blocks import Context, FourBlocks, Letter, Mind
from planspell.four_blocks_loss import Costs, letter_costs
from planspell.paths import RUNS
from sessions.four_blocks.fresh_runs import VARIANTS

FORCE = 1000.0  # added to the choice so that it always goes one way


class Parts(NamedTuple):
    """One stage of the model for every letter, or every tick and letter."""

    state: torch.Tensor  # letter's own state after the context layers
    seen: torch.Tensor  # what attention brought back, per tick
    neurons: torch.Tensor  # per tick
    synchrony: torch.Tensor  # per tick
    weights: torch.Tensor  # attention weights, per tick, averaged over heads
    query_change: torch.Tensor  # size of the query change relative to the query, per tick


class Recorder(FourBlocks):
    """The same model, keeping what passes between its blocks."""

    def forward(self, text: torch.Tensor) -> list[Letter]:
        """Clear the notes, then run as usual."""
        self.notes: dict[str, list[torch.Tensor]] = {}
        return super().forward(text)

    def note(self, name: str, value: torch.Tensor) -> None:
        """Keep one value."""
        self.notes.setdefault(name, []).append(value.detach())

    def read(self, text: torch.Tensor) -> Context:
        """Read the text, keeping each letter's own state."""
        handle = self.norm.register_forward_hook(lambda _m, _i, out: self.note("state", out))
        context = super().read(text)
        handle.remove()
        return context

    def look_everywhere(self, context: Context, change: torch.Tensor) -> torch.Tensor:
        """Attend as usual, keeping the weights and the size of the query change."""
        batch, heads, time, size = context.keys.shape
        moved = change.view(batch, time, -1)
        query = (context.queries + moved).view(batch, time, heads, size).transpose(1, 2)
        scores = query @ context.keys.transpose(2, 3) / math.sqrt(size)
        later = torch.ones(time, time, dtype=torch.bool).triu(1)
        weights = scores.masked_fill(later, -1e9).softmax(-1).mean(1)
        self.note("weights", weights.flatten(0, 1))
        ratio = moved.norm(dim=-1) / context.queries.norm(dim=-1)
        self.note("query_change", ratio.flatten())
        return super().look_everywhere(context, change)

    def tick(self, seen: torch.Tensor, mind: Mind) -> tuple[Mind, tuple[torch.Tensor, ...]]:
        """Take a tick, keeping what went in and what reason made of it."""
        mind, rest = super().tick(seen, mind)
        self.note("seen", seen)
        self.note("neurons", mind.neurons)
        self.note("synchrony", mind.alpha / torch.sqrt(mind.beta))
        return mind, rest

    def parts(self) -> Parts:
        """Return the notes of the last text: ticks first, then letters."""
        stacked = {name: torch.stack(values) for name, values in self.notes.items()}
        stacked["state"] = stacked["state"][0].flatten(0, 1)
        return Parts(**{name: stacked[name] for name in Parts._fields})


class ShuffledInput(nn.Module):
    """Intuition, with one of its two inputs swapped for another letter's."""

    def __init__(self, inner: nn.Module, first: int, last: int) -> None:
        """Remember which columns to swap."""
        super().__init__()
        self.inner, self.first, self.last = inner, first, last

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Swap the columns between letters, then guess as usual."""
        generator = torch.Generator().manual_seed(0)
        order = torch.randperm(len(inputs), generator=generator)
        mixed = inputs.clone()
        mixed[:, self.first : self.last] = inputs[order, self.first : self.last]
        return self.inner(mixed)


def load_recorder(name: str) -> Recorder:
    """Load the trained run."""
    model = Recorder(VARIANTS["pick"])
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    return model.eval()


@torch.no_grad()
def costs_of(model: FourBlocks, windows: torch.Tensor, batch: int = 32) -> Costs:
    """Return the cost of every letter."""
    parts = [letter_costs(model(text), text) for text in windows.split(batch)]
    return Costs(*[torch.cat(values) for values in zip(*parts)])


@torch.no_grad()
def features(
    model: Recorder, windows: torch.Tensor, batch: int = 32
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Return what is known at each stage of the first tick, and the next bytes."""
    kept: dict[str, list[torch.Tensor]] = {}
    for text in windows.split(batch):
        model(text)
        parts, shape = model.parts(), (len(text), text.shape[1], -1)
        stages = {
            "state": parts.state,
            "seen": parts.seen[0],
            "synchrony": parts.synchrony[0],
            "last_seen": parts.seen[-1],
            "last_synchrony": parts.synchrony[-1],
        }
        for name, value in stages.items():
            kept.setdefault(name, []).append(value.view(shape)[:, :-1].flatten(0, 1))
    joined = {name: torch.cat(values) for name, values in kept.items()}
    return joined, windows[:, 1:].flatten()


def forced(model: FourBlocks, direction: float) -> Any:
    """Make awareness always think (positive) or always look (negative); returns an undo."""
    bias = model.awareness[-1].bias
    original = bias.detach().clone()
    with torch.no_grad():
        bias[0] += direction * FORCE
    return lambda: bias.data.copy_(original)
