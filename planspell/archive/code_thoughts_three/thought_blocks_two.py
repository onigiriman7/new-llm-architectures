"""Competing thoughts, version 2: version 1 with thoughts of fixed, different memory speeds.

Version 1 showed that a thought's help on one letter says almost nothing about the next, so energy
(built from past help) cannot pick the thought that helps next. A slow thought changes little from
letter to letter, so its help should last, and its past help should predict its next. Each thought
remembers for a different number of letters, so they also cannot become copies of each other.
The second change: nobody (intuition alone) no longer gets the advantage of already being on stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional

from planspell.thought_blocks import Rivals, State, ThoughtBlocks, ThoughtConfig

TICKS_PER_LETTER = 2.5  # about what version 1 used; only sets how speeds are read


@dataclass(frozen=True)
class ThoughtConfigTwo(ThoughtConfig):
    """Version 1's sizes and laws; a speed for each thought; silence gets no hold."""

    speeds: tuple[float, ...] = (2.0, 8.0, 32.0, 128.0)  # letters each thought remembers for
    silence_holds: bool = False


class SpeedyRivals(Rivals):
    """Thoughts whose neurons, and watched pairs, change at their own fixed speed."""

    def __init__(self, config: ThoughtConfigTwo) -> None:
        """Create the groups, and fix the speeds in place of version 1's learned fading."""
        super().__init__(config)
        rate = 1 / (torch.tensor(config.speeds) * TICKS_PER_LETTER)
        del self.decay
        self.register_buffer("decay", rate[:, None].expand(-1, config.size).clone())
        self.register_buffer("pace", rate.clamp(max=1.0)[None, :, None])

    def forward(self, seen: torch.Tensor, state: State) -> State:
        """Move every thought one tick, at its own speed."""
        many = state.neurons.shape[1]
        joined = torch.cat([seen[:, None].expand(-1, many, -1), state.neurons], dim=-1)
        hidden = functional.gelu(torch.einsum("bki,kih->bkh", self.norm(joined), self.enter))
        inputs = torch.einsum("bkh,khn->bkn", hidden, self.leave)
        trace = torch.cat([state.trace[..., 1:], inputs[..., None]], dim=-1)
        deep = torch.einsum("bknm,knmh->bknh", trace, self.first) + self.bias
        fresh = (functional.relu(deep) * self.second).sum(-1)
        neurons = torch.lerp(state.neurons, fresh, self.pace)
        fade = torch.exp(-self.decay)
        alpha = fade * state.alpha + self.products(neurons)
        return state._replace(trace=trace, neurons=neurons, alpha=alpha, beta=fade * state.beta + 1)


class ThoughtBlocksTwo(ThoughtBlocks):
    """Version 1's blocks, with thoughts of different speeds."""

    def __init__(self, config: ThoughtConfigTwo) -> None:
        """Create the blocks."""
        super().__init__(config)
        self.rivals = SpeedyRivals(config)
