"""The four-block model: attention, reason, intuition and awareness on one continuous clock.

The clock never resets inside a text. A letter gets ticks until intuition is confident enough (or
the ticks run out), then the next letter arrives and the same neurons carry on. Reason follows
CTM: synapses, neuron-level models, and the synchrony of neuron pairs over the ticks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch
from torch import nn
from torch.nn import functional

from planspell.plain_model import BYTE_VALUES, Block, initialise

LOG2 = math.log(2)
MAX_ENTROPY = math.log(BYTE_VALUES)
MAX_FADE = 15.0


@dataclass(frozen=True)
class FourBlocksConfig:
    """Sizes, the most ticks a letter may take, and how confident intuition must be to emit."""

    width: int = 192
    heads: int = 4
    layers: int = 3
    context: int = 128
    neurons: int = 128
    history: int = 4
    neuron_hidden: int = 8
    pairs: int = 128
    ticks: int = 4
    threshold: float = 0.9
    memory: bool = True  # carry the mind from letter to letter; without it letters run together
    pick: bool = False  # awareness picks looking or thinking outright, instead of blending


class Mind(NamedTuple):
    """Everything that runs on from tick to tick and from letter to letter."""

    trace: torch.Tensor  # each neuron's last few inputs
    neurons: torch.Tensor  # each neuron's state
    alpha: torch.Tensor  # running products of neuron pairs
    beta: torch.Tensor  # running count, faded at the same rate
    push: torch.Tensor  # awareness's push to the neurons
    change: torch.Tensor  # awareness's change to the query


class Context(NamedTuple):
    """What attention looks over: kept once per text."""

    keys: torch.Tensor  # batch, heads, time, size
    values: torch.Tensor
    queries: torch.Tensor  # batch, time, width: each letter's own query


class Letter(NamedTuple):
    """The guesses made for one letter, one per tick."""

    log_probs: torch.Tensor  # ticks, batch, 256
    confidence: torch.Tensor  # ticks, batch
    ran: torch.Tensor  # ticks, batch: was this tick needed?
    think: torch.Tensor  # ticks, batch: 1 is all thinking, 0 is all looking
    sizes: torch.Tensor  # ticks, 4: average size of neurons, synchrony, push and change


class Reason(nn.Module):
    """Synapses, neuron-level models and synchrony, as in CTM."""

    def __init__(self, config: FourBlocksConfig) -> None:
        """Create the neurons and choose which pairs are watched."""
        super().__init__()
        size, hidden = config.neurons, config.neuron_hidden
        inputs = config.width + 2 * size
        self.synapses = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, 2 * size), nn.GELU(), nn.Linear(2 * size, size)
        )
        scale = 1 / math.sqrt(hidden)
        self.first = nn.Parameter(torch.randn(size, config.history, hidden) * scale)
        self.bias = nn.Parameter(torch.zeros(size, hidden))
        self.second = nn.Parameter(torch.randn(size, hidden) * scale)
        self.start_trace = nn.Parameter(torch.randn(size, config.history) * 0.1)
        self.start_neurons = nn.Parameter(torch.randn(size) * 0.1)
        self.decay = nn.Parameter(torch.linspace(0.01, 1.0, config.pairs))
        generator = torch.Generator().manual_seed(1)
        self.register_buffer("left", torch.randint(0, size, (config.pairs,), generator=generator))
        self.register_buffer("right", torch.randint(0, size, (config.pairs,), generator=generator))

    def products(self, neurons: torch.Tensor) -> torch.Tensor:
        """Return the product of every watched pair."""
        return neurons[:, self.left] * neurons[:, self.right]

    def forward(self, seen: torch.Tensor, mind: Mind) -> Mind:
        """Take one tick: new inputs, new neuron states, updated synchrony."""
        inputs = self.synapses(torch.cat([seen, mind.neurons, mind.push], dim=-1))
        trace = torch.cat([mind.trace[:, :, 1:], inputs[:, :, None]], dim=-1)
        hidden = torch.einsum("bnm,nmh->bnh", trace, self.first) + self.bias
        neurons = (functional.relu(hidden) * self.second).sum(-1)
        fade = torch.exp(-self.decay.clamp(0, MAX_FADE))
        alpha = fade * mind.alpha + self.products(neurons)
        return mind._replace(trace=trace, neurons=neurons, alpha=alpha, beta=fade * mind.beta + 1)


class FourBlocks(nn.Module):
    """Attention, reason, intuition and awareness."""

    def __init__(self, config: FourBlocksConfig) -> None:
        """Create the four blocks."""
        super().__init__()
        self.config = config
        width, size, pairs = config.width, config.neurons, config.pairs
        self.token = nn.Embedding(BYTE_VALUES, width)
        self.position = nn.Embedding(config.context, width)
        self.layers = nn.ModuleList([Block(width, config.heads) for _ in range(config.layers)])
        self.norm = nn.LayerNorm(width)
        self.lookup = nn.Linear(width, 3 * width)
        self.attended = nn.Linear(width, width)
        self.intuition = nn.Sequential(
            nn.LayerNorm(width + pairs),
            nn.Linear(width + pairs, width),
            nn.GELU(),
            nn.Linear(width, BYTE_VALUES),
        )
        seen = 1 + size + pairs
        self.awareness = nn.Sequential(
            nn.LayerNorm(seen), nn.Linear(seen, size), nn.GELU(), nn.Linear(size, 1 + size + width)
        )
        self.apply(initialise)
        self.reason = Reason(config)

    def read(self, text: torch.Tensor) -> Context:
        """Run the context layers once and keep keys, values and queries."""
        batch, time = text.shape
        state = self.token(text) + self.position(torch.arange(time, device=text.device))
        for layer in self.layers:
            state = layer(state)
        query, key, value = self.lookup(self.norm(state)).chunk(3, dim=-1)
        shape = (batch, time, self.config.heads, -1)
        return Context(key.view(shape).transpose(1, 2), value.view(shape).transpose(1, 2), query)

    def start(self, batch: int) -> Mind:
        """Return the mind before the first letter."""
        reason, config = self.reason, self.config
        neurons = reason.start_neurons.expand(batch, -1)
        products = reason.products(neurons)
        return Mind(
            reason.start_trace.expand(batch, -1, -1),
            neurons,
            products,
            torch.ones_like(products),
            products.new_zeros(batch, config.neurons),
            products.new_zeros(batch, config.width),
        )

    def look(self, context: Context, place: int, change: torch.Tensor) -> torch.Tensor:
        """Attend from one letter over itself and everything before it."""
        batch, heads, _, size = context.keys.shape
        query = (context.queries[:, place] + change).view(batch, heads, 1, size)
        scores = query @ context.keys.transpose(2, 3) / math.sqrt(size)
        later = torch.arange(context.keys.shape[2], device=scores.device) > place
        weights = torch.softmax(scores.masked_fill(later, -1e9), dim=-1)
        return self.attended((weights @ context.values).reshape(batch, -1))

    def look_everywhere(self, context: Context, change: torch.Tensor) -> torch.Tensor:
        """Attend from every letter at once, each over itself and everything before it."""
        batch, heads, time, size = context.keys.shape
        query = context.queries + change.view(batch, time, -1)
        query = query.view(batch, time, heads, size).transpose(1, 2)
        found = functional.scaled_dot_product_attention(
            query, context.keys, context.values, is_causal=True
        )
        return self.attended(found.transpose(1, 2).reshape(batch * time, -1))

    def tick(self, seen: torch.Tensor, mind: Mind) -> tuple[Mind, tuple[torch.Tensor, ...]]:
        """Take one tick: reason about what was seen, guess, then decide what to do next."""
        mind = self.reason(seen, mind)
        synchrony = mind.alpha / torch.sqrt(mind.beta)
        guess = functional.log_softmax(self.intuition(torch.cat([seen, synchrony], -1)), dim=-1)
        confidence = 1 + (guess.exp() * guess).sum(-1) / MAX_ENTROPY
        told = torch.cat([confidence[:, None], mind.neurons, synchrony], dim=-1)
        size = self.config.neurons
        decision = self.awareness(told)
        think = torch.sigmoid(decision[:, :1])
        if self.config.pick:  # a hard 0 or 1 going forward, a smooth signal going back
            think = (think > 0.5).to(think.dtype) + think - think.detach()
        push, change = think * decision[:, 1 : 1 + size], (1 - think) * decision[:, 1 + size :]
        parts = (mind.neurons, synchrony, push, change)
        sizes = torch.stack([part.detach().abs().mean() for part in parts])
        mind = mind._replace(push=push, change=change)
        return mind, (guess, confidence, think[:, 0], sizes)

    def think_through(
        self, look: Callable[[torch.Tensor], torch.Tensor], mind: Mind
    ) -> tuple[Mind, Letter]:
        """Tick until confident; texts that are done keep their mind as it is."""
        running = torch.ones(len(mind.neurons), dtype=torch.bool, device=mind.neurons.device)
        guesses, notes, sizes = [], [], []
        for _ in range(self.config.ticks):
            moved, (guess, confidence, think, size) = self.tick(look(mind.change), mind)
            mind = Mind(*[_keep(running, new, old) for new, old in zip(moved, mind)])
            guesses.append(guess)
            sizes.append(size)
            notes.append(torch.stack([confidence, running.to(confidence.dtype), think]))
            running = running & (confidence.detach() < self.config.threshold)
        confidence, ran, think = torch.stack(notes, dim=1)
        return mind, Letter(torch.stack(guesses), confidence, ran > 0, think, torch.stack(sizes))

    def letter(self, context: Context, place: int, mind: Mind) -> tuple[Mind, Letter]:
        """Think about one letter."""
        return self.think_through(lambda change: self.look(context, place, change), mind)

    def all_letters(self, text: torch.Tensor) -> list[Letter]:
        """Think about every letter at the same time, each starting from a fresh mind."""
        batch, time = text.shape
        context = self.read(text)
        fresh = self.start(batch * time)
        _, all_of_them = self.think_through(lambda c: self.look_everywhere(context, c), fresh)
        ticks = len(all_of_them.ran)
        by_letter = [x.view(ticks, batch, time, *x.shape[2:]) for x in all_of_them[:4]]
        return [
            Letter(*[part[:, :, place] for part in by_letter], all_of_them.sizes)
            for place in range(time)
        ]

    def forward(self, text: torch.Tensor) -> list[Letter]:
        """Read a text and return the guesses for the byte after each letter."""
        if not self.config.memory:
            return self.all_letters(text)
        context, mind, letters = self.read(text), self.start(len(text)), []
        for place in range(text.shape[1]):
            mind, letter = self.letter(context, place, mind)
            letters.append(letter)
        return letters


def _keep(running: torch.Tensor, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    """Use the new values only where the text is still thinking."""
    return torch.where(running.view(-1, *[1] * (new.dim() - 1)), new, old)
