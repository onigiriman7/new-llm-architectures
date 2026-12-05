"""Competing thoughts, version 2: thoughts of different speeds, which can merge while both live.

Each thought has its own memory speed, so it cannot become a copy of another. Two thoughts that are
both strong can merge: a joint thought speaks with half of each voice plus a voice of its own, from
pairs made of one neuron of each, which are strong only when both are active together. Joint
thoughts are scored and tire like the others, so a merger lasts only if it earns its place.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from planspell.four_blocks import MAX_ENTROPY, Context
from planspell.plain_model import BYTE_VALUES, INIT_STD
from planspell.thought_blocks import Knobs, Rivals, State, ThoughtBlocks, ThoughtConfig, keep

TICKS_PER_LETTER = 2.7  # about what the first version used; only sets how speeds are read


@dataclass(frozen=True)
class ThoughtConfigTwo(ThoughtConfig):
    """Version 1's sizes and laws, and how many letters each thought remembers for."""

    speeds: tuple[float, ...] = (2.0, 8.0, 32.0, 128.0)


class SpeedyRivals(Rivals):
    """Thoughts whose neurons, and watched pairs, change at their own fixed speed."""

    def __init__(self, config: ThoughtConfigTwo) -> None:
        """Create the groups, the joint pairs, and the fixed speeds."""
        super().__init__(config)
        many, size = config.thoughts, config.size
        joint = [(a, b) for a in range(many) for b in range(a + 1, many)]
        letters = torch.tensor(config.speeds) * TICKS_PER_LETTER
        slow = torch.stack([torch.maximum(letters[a], letters[b]) for a, b in joint])
        del self.decay
        rows = 1 / torch.cat([letters, slow])
        self.register_buffer("decay", rows[:, None].expand(-1, size).clone())
        self.register_buffer("pace", (1 / letters).clamp(max=1.0)[None, :, None])
        self.register_buffer("first_of", torch.tensor([a for a, _ in joint]))
        self.register_buffer("second_of", torch.tensor([b for _, b in joint]))
        generator = torch.Generator().manual_seed(2)
        pairs = torch.randint(0, size, (2, len(joint), size), generator=generator)
        self.register_buffer("across", pairs)

    def products(self, neurons: torch.Tensor) -> torch.Tensor:
        """Return the pairs within every thought, then the pairs across every two thoughts."""
        left, right = self.across[0], self.across[1]
        batch = len(neurons)
        one = neurons[:, self.first_of].gather(2, left.expand(batch, -1, -1))
        two = neurons[:, self.second_of].gather(2, right.expand(batch, -1, -1))
        return torch.cat([super().products(neurons), one * two], dim=1)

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
    """Attention, rival thoughts that can merge, intuition, and the stage."""

    config: ThoughtConfigTwo
    binding: float = 1.0  # how much of a joint thought's own voice is heard (0 for a control)

    def __init__(self, config: ThoughtConfigTwo) -> None:
        """Create the blocks, and a voice for every joint thought."""
        super().__init__(config)
        self.rivals = SpeedyRivals(config)
        self.joints = len(self.rivals.first_of)
        self.bind = nn.Parameter(
            torch.randn(self.joints, config.size, 4 * config.width) * INIT_STD
        )

    def begin(self, batch: int) -> State:
        """Return the mind before the first letter."""
        rivals, empty = self.rivals, self.voice.new_zeros
        neurons = rivals.start_neurons.expand(batch, -1, -1)
        products = rivals.products(neurons)
        rows = products.shape[1]
        return State(
            rivals.start_trace.expand(batch, -1, -1, -1),
            neurons,
            products,
            torch.ones_like(products),
            empty(batch, rows),
            empty(batch, rows),
            torch.zeros(batch, dtype=torch.long, device=self.voice.device),
            empty(batch, 1 + rows, BYTE_VALUES),
        )

    def joined(self, values: torch.Tensor) -> torch.Tensor:
        """Return the average of the two partners of every joint thought."""
        return (values[:, self.rivals.first_of] + values[:, self.rivals.second_of]) / 2

    def heard(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        """Return what every thought, and then every joint thought, says and asks; silence first."""
        many = self.config.thoughts
        signal = self.quiet(state.alpha / torch.sqrt(state.beta))
        voice = torch.einsum("bkp,kpw->bkw", signal[:, :many], self.voice)
        own = torch.einsum("bkp,kpw->bkw", signal[:, many:], self.bind)
        ask = torch.einsum("bkp,kpw->bkw", signal[:, :many], self.ask)
        voices = [voice, self.joined(voice) + self.binding * own]
        asks = [ask, self.joined(ask)]
        none = voice.new_zeros(len(voice), 1, 1)
        return (
            torch.cat([none.expand(-1, -1, voice.shape[-1]), *voices], 1),
            torch.cat([none.expand(-1, -1, ask.shape[-1]), *asks], 1),
        )

    def choose(self, state: State, dopamine: torch.Tensor, knobs: Knobs) -> State:
        """Feed and tire everyone; a joint thought may speak only while both partners live."""
        config, many = self.config, self.config.thoughts
        places = 1 + many + self.joints
        energy = config.energy_kept * state.energy
        if knobs.feeding:
            energy = energy + config.feed * dopamine
        on = functional.one_hot(state.stage, places)[:, 1:].bool()
        tired = torch.where(
            on,
            config.tired_kept * state.tired + (config.tiring if knobs.tiring else 0.0),
            config.rested_kept * state.tired,
        )
        alive = (energy - tired)[:, :many] > 0
        both = alive[:, self.rivals.first_of] & alive[:, self.rivals.second_of]
        strength = (energy - tired).clone()
        strength[:, many:] = strength[:, many:].masked_fill(~both, -torch.inf)
        strength = torch.cat([strength.new_zeros(len(strength), 1), strength], 1)
        holding = config.hold * functional.one_hot(state.stage, places)
        holding[:, 0] = 0  # only a thought has the advantage of already speaking, never silence
        strength = strength + holding
        stage = strength.argmax(1)
        if knobs.explore > 0:
            free = torch.rand(len(stage)) < knobs.explore
            stage = torch.where(free, torch.randint(0, places, stage.shape), stage)
        return state._replace(energy=energy, tired=tired, stage=stage)

    def ponder(
        self, context: Context, place: int, state: State
    ) -> tuple[State, list[torch.Tensor]]:
        """Tick until confident, keeping gradients only for what is said on stage."""
        batch = torch.arange(len(state.stage))
        running = torch.ones(len(batch), dtype=torch.bool)
        _, asks = self.heard(state)
        notes: list[list[torch.Tensor]] = [[], [], []]
        for _ in range(self.config.ticks):
            seen = self.look(context, place, asks[batch, state.stage])
            moved = self.rivals(seen, state)
            voices, asks = self.heard(moved)
            mine = self.say(seen, voices[batch, state.stage][:, None])[:, 0]
            with torch.no_grad():
                said = self.say(seen, voices)
            said = said.index_put((batch, state.stage), mine)
            sure = 1 + (mine.exp() * mine).sum(-1) / MAX_ENTROPY
            for note, value in zip(notes, (said, sure, running)):
                note.append(value)
            state = keep(running, moved, state)
            running = running & (sure.detach() < self.config.threshold)
        return state, [torch.stack(note) for note in notes]
