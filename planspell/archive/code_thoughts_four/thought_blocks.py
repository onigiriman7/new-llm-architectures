"""Competing thoughts: reason is several rivals, and awareness is the stage one of them holds.

Every thought is a group of neurons that always runs. After each letter is revealed, a thought gets
dopamine: the bits it would have saved over intuition alone. Dopamine feeds its energy, energy
fades, and the thought on stage tires. The strongest holds the stage, or nobody does and intuition
works by habit. Intuition hears only the thought on stage, which may also ask attention to look
elsewhere. Attention sees only its own block of letters; the thoughts run on from block to block.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional

from planspell.focus_blocks import FocusBlocks, FocusConfig
from planspell.four_blocks import LOG2, MAX_ENTROPY, Context
from planspell.plain_model import BYTE_VALUES, INIT_STD

NOBODY = 0  # the stage number that means intuition works alone; thought k holds number k + 1
LIMIT = 4.0  # the most dopamine, in bits, that one letter can give


@dataclass(frozen=True)
class ThoughtConfig(FocusConfig):
    """Sizes, and the laws of energy. All values are first guesses, fixed before any test."""

    context: int = 32  # letters attention can see at most
    ticks: int = 3
    thoughts: int = 4
    size: int = 32  # neurons, and watched pairs, of one thought
    energy_kept: float = 0.95  # each letter
    feed: float = 0.3  # energy per bit of dopamine
    tiring: float = 0.05  # tiredness per letter on stage
    tired_kept: float = 0.98  # on stage
    rested_kept: float = 0.95  # off stage
    hold: float = 0.5  # advantage of the thought already on stage
    silence_holds: bool = True  # version 1's flaw: nobody had that advantage too


class Knobs(NamedTuple):
    """Ways to disturb the mind, for the controls of the behaviour tests."""

    feeding: bool = True
    tiring: bool = True
    shuffled: bool = False  # each text gets another text's dopamine
    forget_every: int = 0  # start a fresh mind every so many letters (0 is never)
    explore: float = 0.0  # share of letters whose stage is drawn at random (training only)


class State(NamedTuple):
    """Everything that runs on from letter to letter. Sizes: batch, thoughts, ..."""

    trace: torch.Tensor
    neurons: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    energy: torch.Tensor
    tired: torch.Tensor
    stage: torch.Tensor  # batch: who is on stage
    expected: torch.Tensor  # batch, 1 + thoughts, 256: what each would have said last letter


class Step(NamedTuple):
    """What happened at one letter."""

    log_probs: torch.Tensor  # ticks, batch, 256: what was said with the stage as it was
    confidence: torch.Tensor  # ticks, batch
    ran: torch.Tensor  # ticks, batch
    answer: torch.Tensor  # batch, 256: the most confident tick that ran
    candidates: torch.Tensor  # batch, 1 + thoughts, 256: at that tick, hearing each in turn
    stage: torch.Tensor
    energy: torch.Tensor
    tired: torch.Tensor
    dopamine: torch.Tensor  # batch, thoughts: for the letter just revealed


class Rivals(nn.Module):
    """The neurons of every thought, each group with its own weights."""

    def __init__(self, config: ThoughtConfig) -> None:
        """Create the groups and choose which pairs each one watches."""
        super().__init__()
        many, size, history = config.thoughts, config.size, config.history
        inputs, hidden = config.width + size, config.neuron_hidden
        self.norm = nn.LayerNorm(inputs)
        self.enter = nn.Parameter(torch.randn(many, inputs, 2 * size) / math.sqrt(inputs))
        self.leave = nn.Parameter(torch.randn(many, 2 * size, size) / math.sqrt(2 * size))
        scale = 1 / math.sqrt(hidden)
        self.first = nn.Parameter(torch.randn(many, size, history, hidden) * scale)
        self.bias = nn.Parameter(torch.zeros(many, size, hidden))
        self.second = nn.Parameter(torch.randn(many, size, hidden) * scale)
        self.start_trace = nn.Parameter(torch.randn(many, size, history) * 0.1)
        self.start_neurons = nn.Parameter(torch.randn(many, size) * 0.1)
        self.decay = nn.Parameter(torch.linspace(0.01, 1.0, size).repeat(many, 1))
        generator = torch.Generator().manual_seed(1)
        for name in ("left", "right"):
            pairs = torch.randint(0, size, (many, size), generator=generator)
            self.register_buffer(name, pairs)

    def products(self, neurons: torch.Tensor) -> torch.Tensor:
        """Return the product of every watched pair of every thought."""
        left = self.left.expand(len(neurons), -1, -1)
        right = self.right.expand(len(neurons), -1, -1)
        return neurons.gather(2, left) * neurons.gather(2, right)

    def forward(self, seen: torch.Tensor, state: State) -> State:
        """Move every thought one tick."""
        many = state.neurons.shape[1]
        joined = torch.cat([seen[:, None].expand(-1, many, -1), state.neurons], dim=-1)
        hidden = functional.gelu(torch.einsum("bki,kih->bkh", self.norm(joined), self.enter))
        inputs = torch.einsum("bkh,khn->bkn", hidden, self.leave)
        trace = torch.cat([state.trace[..., 1:], inputs[..., None]], dim=-1)
        deep = torch.einsum("bknm,knmh->bknh", trace, self.first) + self.bias
        neurons = (functional.relu(deep) * self.second).sum(-1)
        fade = torch.exp(-self.decay.clamp(0, 15.0))
        alpha = fade * state.alpha + self.products(neurons)
        return state._replace(trace=trace, neurons=neurons, alpha=alpha, beta=fade * state.beta + 1)


class ThoughtBlocks(FocusBlocks):
    """Attention, rival thoughts (reason), intuition, and the stage (awareness)."""

    config: ThoughtConfig

    def __init__(self, config: ThoughtConfig) -> None:
        """Create the blocks; the old reason and awareness are not used."""
        super().__init__(config)
        del self.reason, self.awareness
        many, size, width = config.thoughts, config.size, config.width
        self.rivals = Rivals(config)
        self.quiet = nn.LayerNorm(size)
        self.voice = nn.Parameter(torch.randn(many, size, 4 * width) * INIT_STD)
        self.ask = nn.Parameter(torch.zeros(many, size, width))
        del self.intuition.hear, self.intuition.quiet

    def begin(self, batch: int) -> State:
        """Return the mind before the first letter."""
        rivals, many, empty = self.rivals, self.config.thoughts, self.voice.new_zeros
        neurons = rivals.start_neurons.expand(batch, -1, -1)
        products = rivals.products(neurons)
        return State(
            rivals.start_trace.expand(batch, -1, -1, -1),
            neurons,
            products,
            torch.ones_like(products),
            empty(batch, many),
            empty(batch, many),
            torch.zeros(batch, dtype=torch.long, device=self.voice.device),
            empty(batch, 1 + many, BYTE_VALUES),
        )

    def heard(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        """Return each thought's voice, and what it asks attention; silence comes first."""
        signal = self.quiet(state.alpha / torch.sqrt(state.beta))
        voice = torch.einsum("bkp,kpw->bkw", signal, self.voice)
        ask = torch.einsum("bkp,kpw->bkw", signal, self.ask)
        none = voice.new_zeros(len(voice), 1, 1)
        return (
            torch.cat([none.expand(-1, -1, voice.shape[-1]), voice], 1),
            torch.cat([none.expand(-1, -1, ask.shape[-1]), ask], 1),
        )

    def say(self, seen: torch.Tensor, voices: torch.Tensor) -> torch.Tensor:
        """Return what intuition says hearing nobody, and hearing each thought."""
        hidden = self.intuition.see(seen)[:, None] + voices
        return functional.log_softmax(self.intuition.say(functional.gelu(hidden)), dim=-1)

    def habits(self, text: torch.Tensor) -> torch.Tensor:
        """Return what intuition says alone, at one look per letter: batch, time, 256."""
        batch, time = text.shape
        context = self.read(text)
        still = context.queries.new_zeros(batch * time, self.config.width)
        hidden = functional.gelu(self.intuition.see(self.look_everywhere(context, still)))
        said = functional.log_softmax(self.intuition.say(hidden), dim=-1)
        return said.view(batch, time, -1)

    def reward(self, state: State, letter: torch.Tensor, knobs: Knobs) -> torch.Tensor:
        """Return each thought's dopamine: the bits it would have saved over habit."""
        place = letter[:, None, None].expand(-1, state.expected.shape[1], 1)
        told = state.expected.gather(2, place)[..., 0]
        saved = ((told[:, 1:] - told[:, :1]) / LOG2).clamp(-LIMIT, LIMIT)
        return saved.roll(1, 0) if knobs.shuffled else saved

    def choose(self, state: State, dopamine: torch.Tensor, knobs: Knobs) -> State:
        """Feed and tire the thoughts, then see who holds the stage."""
        config, places = self.config, 1 + self.config.thoughts
        energy = config.energy_kept * state.energy
        if knobs.feeding:
            energy = energy + config.feed * dopamine
        on = functional.one_hot(state.stage, places)[:, 1:].bool()
        tired = torch.where(
            on,
            config.tired_kept * state.tired + (config.tiring if knobs.tiring else 0.0),
            config.rested_kept * state.tired,
        )
        none = energy.new_zeros(len(energy), 1)
        strength = torch.cat([none, energy - tired], 1)
        holding = config.hold * functional.one_hot(state.stage, places)
        if not config.silence_holds:
            holding[:, NOBODY] = 0.0
        stage = (strength + holding).argmax(1)
        if knobs.explore > 0:
            free = torch.rand(len(stage)) < knobs.explore
            stage = torch.where(free, torch.randint(0, places, stage.shape), stage)
        return state._replace(energy=energy, tired=tired, stage=stage)

    def ponder(
        self, context: Context, place: int, state: State
    ) -> tuple[State, list[torch.Tensor]]:
        """Tick until confident; texts that are done keep their mind as it is."""
        batch = torch.arange(len(state.stage))
        running = torch.ones(len(batch), dtype=torch.bool)
        _, asks = self.heard(state)
        notes: list[list[torch.Tensor]] = [[], [], []]
        for _ in range(self.config.ticks):
            seen = self.look(context, place, asks[batch, state.stage])
            moved = self.rivals(seen, state)
            voices, asks = self.heard(moved)
            said = self.say(seen, voices)
            mine = said[batch, state.stage]
            sure = 1 + (mine.exp() * mine).sum(-1) / MAX_ENTROPY
            for note, value in zip(notes, (said, sure, running)):
                note.append(value)
            state = keep(running, moved, state)
            running = running & (sure.detach() < self.config.threshold)
        return state, [torch.stack(note) for note in notes]

    def letter(
        self, context: Context, place: int, letter: torch.Tensor, state: State, knobs: Knobs
    ) -> tuple[State, Step]:
        """Learn from the letter just revealed, think about the next one."""
        with torch.no_grad():
            dopamine = self.reward(state, letter, knobs)
            state = self.choose(state, dopamine, knobs)
        state, (said, sure, ran) = self.ponder(context, place, state)
        batch = torch.arange(len(letter))
        best = sure.masked_fill(~ran, -1.0).argmax(0)
        candidates = said[best, batch]
        mine = (said[:, batch, state.stage], sure, ran, candidates[batch, state.stage])
        step = Step(*mine, candidates, state.stage, state.energy, state.tired, dopamine)
        return state._replace(expected=candidates.detach()), step

    def run(
        self, text: torch.Tensor, state: State | None = None, knobs: Knobs | None = None
    ) -> tuple[State, list[Step]]:
        """Read a text of whole blocks; the thoughts carry on from block to block."""
        knobs, steps = knobs or Knobs(), []
        mind = self.begin(len(text)) if state is None else state
        for start in range(0, text.shape[1], self.config.context):
            block = text[:, start : start + self.config.context]
            context = self.read(block)
            for place in range(block.shape[1]):
                if knobs.forget_every and (start + place) % knobs.forget_every == 0:
                    mind = self.begin(len(text))
                mind, step = self.letter(context, place, block[:, place], mind, knobs)
                steps.append(step)
        return mind, steps


def keep(running: torch.Tensor, new: State, old: State) -> State:
    """Use the new values only where the text is still thinking."""
    parts = [torch.where(running.view(-1, *[1] * (a.dim() - 1)), a, b) for a, b in zip(new, old)]
    return type(new)(*parts)


def detached(state: State) -> State:
    """Return the mind without its past gradients."""
    return type(state)(*[part.detach() for part in state])
