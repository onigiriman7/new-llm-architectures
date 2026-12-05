"""Version 4: one memory, read as P, I and D; a feeling first, then looks until sure.

No rivals, no stage, no awareness. One block of neurons is the memory. Its watched pairs come in
three groups that reason reads: P, pairs that fade fast (what is happening now); I, pairs that fade
slowly (what has built up); D, how much a third, fast group moved over the last letter (change).
Every letter starts with a feeling: intuition guesses from the memory alone, without seeing the
text. Then attention looks, asked by the memory, the memory moves, and intuition guesses again,
until it is sure or the looks run out. Every guess is kept, so the loss can score all of them.

The memory moves only when attention looks. In the first run a sure feeling could skip every look;
the memory then stood still, the next feeling was the same and as sure, and the text was stuck for
good (a trance). `least_looks` = 1 makes every letter look at least once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional

from planspell.four_blocks import MAX_ENTROPY, Context
from planspell.thought_blocks import Knobs, Rivals, ThoughtBlocks, ThoughtConfig, keep
from planspell.thought_blocks_two import TICKS_PER_LETTER

GROUPS = 3  # P, I and D


@dataclass(frozen=True)
class ThoughtConfigFour(ThoughtConfig):
    """One memory of three equal groups of pairs. First guesses, set before training."""

    thoughts: int = 1
    size: int = 96  # neurons, and watched pairs: 32 each for P, I and D
    fast: float = 2.0  # letters the P and D pairs remember for
    slow: float = 64.0  # letters the I pairs remember for
    unsure_cost: float = 0.1  # the cost of a tick spent unsure (the price of thinking)
    least_looks: int = 0  # the first run's 0 let a sure feeling stop all looks, freezing memory


class StateFour(NamedTuple):
    """What runs on from letter to letter. Sizes: batch, 1, ... and batch, group."""

    trace: torch.Tensor
    neurons: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    start: torch.Tensor  # the D pairs' synchrony when this letter began
    change: torch.Tensor  # how far the D pairs moved over the last letter


class StepFour(NamedTuple):
    """What happened at one letter. Tick 0 is the feeling; a tick that did not run repeats."""

    guesses: torch.Tensor  # ticks, batch, 256: the guess standing after each tick
    sure: torch.Tensor  # ticks, batch
    ran: torch.Tensor  # ticks, batch
    answer: torch.Tensor  # batch, 256: the last guess
    change: torch.Tensor  # batch, group: D after the letter


class Memory(Rivals):
    """One block of neurons whose pairs fade at fixed speeds: fast for P and D, slow for I."""

    def __init__(self, config: ThoughtConfigFour) -> None:
        """Create the neurons and fix how fast each group of pairs fades."""
        super().__init__(config)
        group = config.size // GROUPS
        speeds = torch.tensor([config.fast, config.slow, config.fast]).repeat_interleave(group)
        del self.decay
        self.register_buffer("decay", (1 / (speeds * TICKS_PER_LETTER))[None])


class ThoughtBlocksFour(ThoughtBlocks):
    """Attention, one PID memory, and intuition, which feels first and then looks."""

    config: ThoughtConfigFour

    def __init__(self, config: ThoughtConfigFour) -> None:
        """Create the blocks; each group of pairs is quieted on its own."""
        super().__init__(config)
        self.rivals = Memory(config)
        self.quiet = nn.LayerNorm(config.size // GROUPS)

    def synchrony(self, state: StateFour) -> torch.Tensor:
        """Return every watched pair's synchrony: batch, size."""
        return (state.alpha / torch.sqrt(state.beta))[:, 0]

    def signal(self, state: StateFour) -> torch.Tensor:
        """Return P, I and D, each quieted: batch, 1, size."""
        p, i, _ = self.synchrony(state).chunk(GROUPS, -1)
        return self.quiet(torch.stack([p, i, state.change], 1)).flatten(1)[:, None]

    def begin(self, batch: int) -> StateFour:
        """Return the mind before the first letter."""
        trace, neurons, alpha, beta = super().begin(batch)[:4]
        still = (alpha / torch.sqrt(beta))[:, 0].chunk(GROUPS, -1)[2]
        return StateFour(trace, neurons, alpha, beta, still, torch.zeros_like(still))

    def guess(self, seen: torch.Tensor, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return intuition's guess, hearing the memory, and how sure it is."""
        voice = torch.einsum("bkp,kpw->bw", signal, self.voice)
        said = functional.log_softmax(
            self.intuition.say(functional.gelu(self.intuition.see(seen) + voice)), dim=-1
        )
        return said, 1 + (said.exp() * said).sum(-1) / MAX_ENTROPY

    def ponder(
        self, context: Context, place: int, state: StateFour
    ) -> tuple[StateFour, list[torch.Tensor]]:
        """Feel, then look until sure; texts that are done keep their mind and their guess."""
        signal = self.signal(state)
        said, sure = self.guess(context.queries.new_zeros(len(signal), self.config.width), signal)
        running = torch.ones(len(signal), dtype=torch.bool)
        notes = [[said], [sure], [running]]
        for look in range(self.config.ticks):
            if look >= self.config.least_looks:
                running = running & (sure.detach() < self.config.threshold)
            seen = self.look(context, place, torch.einsum("bkp,kpw->bw", signal, self.ask))
            moved = self.rivals(seen, state)
            moved = moved._replace(change=self.synchrony(moved).chunk(GROUPS, -1)[2] - state.start)
            fresh, fresh_sure = self.guess(seen, self.signal(moved))
            said = torch.where(running[:, None], fresh, said)
            sure = torch.where(running, fresh_sure, sure)
            state = keep(running, moved, state)
            signal = self.signal(state)
            for note, value in zip(notes, (said, sure, running)):
                note.append(value)
        return state, [torch.stack(note) for note in notes]

    def letter(
        self, context: Context, place: int, letter: torch.Tensor, state: StateFour, knobs: Knobs
    ) -> tuple[StateFour, StepFour]:
        """Mark where the D pairs begin, then feel and look."""
        state = state._replace(start=self.synchrony(state).chunk(GROUPS, -1)[2])
        state, (said, sure, ran) = self.ponder(context, place, state)
        return state, StepFour(said, sure, ran, said[-1], state.change)
