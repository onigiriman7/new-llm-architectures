"""The four blocks, where awareness only shifts focus and intuition can work without reasoning.

Every tick: attention looks, reason moves its neurons, intuition guesses. Intuition always hears
reason, through the neuron pairs awareness is focused on. Awareness then does one of two things:
focus on other pairs, or look elsewhere. Intuition can also be run by itself (`habits`).

In this model `Mind.push` holds the focus: how much intuition listens to each pair (average 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from planspell.four_blocks import MAX_ENTROPY, Context, FourBlocks, FourBlocksConfig, Mind, Reason
from planspell.plain_model import BYTE_VALUES, INIT_STD, initialise


@dataclass(frozen=True)
class FocusConfig(FourBlocksConfig):
    """The sizes, plus two settings of the base that were chosen in a short trial."""

    shortcut: bool = True  # what attention hands on is what was asked plus what was found
    small_start: bool = True  # start the context layers small, as the plain model does


class FocusReason(Reason):
    """Synapses, neuron-level models and synchrony; awareness does not push the neurons."""

    def __init__(self, config: FourBlocksConfig) -> None:
        """Create the neurons; the synapses read what was seen and the neurons."""
        super().__init__(config)
        size = config.neurons
        inputs = config.width + size
        self.synapses = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, 2 * size), nn.GELU(), nn.Linear(2 * size, size)
        )

    def forward(self, seen: torch.Tensor, mind: Mind) -> Mind:
        """Take one tick: new inputs, new neuron states, updated synchrony."""
        inputs = self.synapses(torch.cat([seen, mind.neurons], dim=-1))
        return self.advance(inputs, mind)

    def advance(self, inputs: torch.Tensor, mind: Mind) -> Mind:
        """Move the neurons and their synchrony one tick."""
        trace = torch.cat([mind.trace[:, :, 1:], inputs[:, :, None]], dim=-1)
        hidden = torch.einsum("bnm,nmh->bnh", trace, self.first) + self.bias
        neurons = (functional.relu(hidden) * self.second).sum(-1)
        fade = torch.exp(-self.decay.clamp(0, 15.0))
        alpha = fade * mind.alpha + self.products(neurons)
        return mind._replace(trace=trace, neurons=neurons, alpha=alpha, beta=fade * mind.beta + 1)


class Intuition(nn.Module):
    """A feed-forward net from what was seen, and what reason says, to the next letter."""

    def __init__(self, config: FourBlocksConfig) -> None:
        """Create it so that hearing reason changes nothing at first."""
        super().__init__()
        width = config.width
        self.see = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width))
        self.quiet = nn.LayerNorm(config.pairs)
        self.hear = nn.Linear(config.pairs, 4 * width, bias=False)
        self.say = nn.Linear(4 * width, BYTE_VALUES)
        self.apply(initialise)
        nn.init.zeros_(self.hear.weight)

    def forward(
        self, seen: torch.Tensor, synchrony: torch.Tensor | None, focus: torch.Tensor | None
    ) -> torch.Tensor:
        """Return the log probabilities of the next letter; without reason if it is absent."""
        hidden = self.see(seen)
        if synchrony is not None and focus is not None:
            hidden = hidden + self.hear(focus * self.quiet(synchrony))
        return functional.log_softmax(self.say(functional.gelu(hidden)), dim=-1)


class FocusBlocks(FourBlocks):
    """Attention, reason, intuition, and awareness that shifts focus."""

    def __init__(self, config: FocusConfig) -> None:
        """Create the four blocks."""
        super().__init__(config)
        self.shortcut = config.shortcut
        seen = 1 + config.neurons + config.pairs
        self.intuition = Intuition(config)
        self.awareness = nn.Sequential(
            nn.LayerNorm(seen),
            nn.Linear(seen, config.neurons),
            nn.GELU(),
            nn.Linear(config.neurons, 1 + config.pairs + config.width),
        )
        self.awareness.apply(initialise)
        self.reason = FocusReason(config)
        if config.small_start:
            for layer in self.layers:
                for linear in (layer.proj, layer.fc_out):
                    nn.init.normal_(linear.weight, std=INIT_STD / math.sqrt(2 * config.layers))

    def start(self, batch: int) -> Mind:
        """Return the mind before the first letter, listening to every pair equally."""
        mind = super().start(batch)
        return mind._replace(push=mind.alpha.new_ones(batch, self.config.pairs))

    def look(self, context: Context, place: int, change: torch.Tensor) -> torch.Tensor:
        """Attend from one letter."""
        found = super().look(context, place, change)
        return found + context.queries[:, place] + change if self.shortcut else found

    def look_everywhere(self, context: Context, change: torch.Tensor) -> torch.Tensor:
        """Attend from every letter at once."""
        found = super().look_everywhere(context, change)
        return found + context.queries.flatten(0, 1) + change if self.shortcut else found

    def habits(self, text: torch.Tensor) -> torch.Tensor:
        """Return what intuition says alone, at one look per letter: batch, time, 256."""
        batch, time = text.shape
        context = self.read(text)
        still = context.queries.new_zeros(batch * time, self.config.width)
        said: torch.Tensor = self.intuition(self.look_everywhere(context, still), None, None)
        return said.view(batch, time, -1)

    def tick(self, seen: torch.Tensor, mind: Mind) -> tuple[Mind, tuple[torch.Tensor, ...]]:
        """Reason, guess while listening to the pairs in focus, then shift the focus."""
        mind = self.reason(seen, mind)
        synchrony = mind.alpha / torch.sqrt(mind.beta)
        guess = self.intuition(seen, synchrony, mind.push)
        confidence = 1 + (guess.exp() * guess).sum(-1) / MAX_ENTROPY
        told = torch.cat([confidence[:, None], mind.neurons, synchrony], dim=-1)
        choice, pairs = self.awareness(told), self.config.pairs
        stay = torch.sigmoid(choice[:, :1])
        if self.config.pick:  # a hard 0 or 1 going forward, a smooth signal going back
            stay = (stay > 0.5).to(stay.dtype) + stay - stay.detach()
        wanted = functional.softmax(choice[:, 1 : 1 + pairs], dim=-1) * pairs
        focus = stay * wanted + (1 - stay) * mind.push
        change = stay * mind.change + (1 - stay) * choice[:, 1 + pairs :]
        parts = (mind.neurons, synchrony, focus, change)
        sizes = torch.stack([part.detach().abs().mean() for part in parts])
        mind = mind._replace(push=focus, change=change)
        return mind, (guess, confidence, stay[:, 0], sizes)
