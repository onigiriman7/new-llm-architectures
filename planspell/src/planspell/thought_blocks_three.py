"""Competing thoughts, version 3: thoughts that look ahead, and an awareness that learns.

Version 2 plus two things. Every thought also guesses the next 4 letters from its voice alone,
spelled by intuition's own last layer, so anything it knows about coming letters must be held in
the thought. Awareness no longer adds up past luck (energy): a small network reads what each thought
holds now (its synchrony) and how surprising the text is (now, built up, and changing), and
predicts how many bits that thought would save on the next letter. The best prediction, less
tiredness, takes the stage. Its training never reaches the thoughts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional

from planspell.four_blocks import LOG2, Context
from planspell.plain_model import INIT_STD
from planspell.thought_blocks import NOBODY, Knobs, State, Step
from planspell.thought_blocks_two import ThoughtBlocksTwo, ThoughtConfigTwo

SURPRISE_SCALE = 8.0  # bits; surprise is divided by this before awareness reads it
SURPRISE_KEPT = 0.9  # each letter, for the built-up surprise


@dataclass(frozen=True)
class ThoughtConfigThree(ThoughtConfigTwo):
    """Version 2, with tiredness in bits of predicted help. First guesses, set before training."""

    ahead: int = 4  # letters each thought guesses ahead
    judge_hidden: int = 64
    tiring: float = 0.01  # tiredness per letter on stage; at most 0.5 bits
    tired_kept: float = 0.98
    rested_kept: float = 0.95
    hold: float = 0.02  # a small advantage for the thought already speaking, against flicker


class StateThree(NamedTuple):
    """Version 2's mind; energy now holds awareness's predicted help; and the surprise so far."""

    trace: torch.Tensor
    neurons: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    energy: torch.Tensor  # batch, thoughts: predicted bits saved on the next letter
    tired: torch.Tensor
    stage: torch.Tensor
    expected: torch.Tensor
    surprise: torch.Tensor  # batch, 3: now, built up, and its change, divided by SURPRISE_SCALE


class StepThree(NamedTuple):
    """Version 1's step, and every thought's guesses of the coming letters."""

    log_probs: torch.Tensor
    confidence: torch.Tensor
    ran: torch.Tensor
    answer: torch.Tensor
    candidates: torch.Tensor
    stage: torch.Tensor
    energy: torch.Tensor  # predicted help, with its gradient (for awareness's loss)
    tired: torch.Tensor
    dopamine: torch.Tensor  # help each thought really gave on the letter just revealed
    ahead: torch.Tensor  # batch, thoughts, ahead, 256: log probabilities of letters 1.. ahead


class ThoughtBlocksThree(ThoughtBlocksTwo):
    """Version 2's blocks, with look-ahead guesses and a learned awareness."""

    config: ThoughtConfigThree

    def __init__(self, config: ThoughtConfigThree) -> None:
        """Create the blocks, the marks for letters ahead, and awareness's small network."""
        super().__init__(config)
        many, width = config.thoughts, config.width
        self.marker = nn.Parameter(torch.randn(config.ahead, 4 * width) * INIT_STD)
        self.judge = nn.Sequential(
            nn.Linear(config.size + 3 + many, config.judge_hidden),
            nn.GELU(),
            nn.Linear(config.judge_hidden, 1),
        )
        nn.init.zeros_(self.judge[2].weight)
        nn.init.zeros_(self.judge[2].bias)

    def begin(self, batch: int) -> StateThree:
        """Return the mind before the first letter."""
        state = super().begin(batch)
        return StateThree(*state, self.marker.new_zeros(batch, 3))

    def felt(self, state: StateThree, letter: torch.Tensor) -> torch.Tensor:
        """Return the surprise now, built up and changing, after the letter just revealed."""
        batch = torch.arange(len(letter))
        said = state.expected[batch, state.stage, letter]
        now = (-said / LOG2 / SURPRISE_SCALE).clamp(0.0, 2.0)
        built = SURPRISE_KEPT * state.surprise[:, 1] + (1 - SURPRISE_KEPT) * now
        return torch.stack([now, built, now - state.surprise[:, 0]], 1)

    def predict(self, state: StateThree) -> torch.Tensor:
        """Return awareness's guess of the bits each thought would save on the next letter."""
        many = self.config.thoughts
        held = self.quiet(state.alpha / torch.sqrt(state.beta)).detach()
        batch = len(held)
        surprise = state.surprise[:, None].expand(-1, many, -1)
        who = torch.eye(many, device=held.device).expand(batch, -1, -1)
        return self.judge(torch.cat([held, surprise, who], -1))[..., 0]

    def choose(self, state: State, dopamine: torch.Tensor, knobs: Knobs) -> State:
        """Tire the speaker; the best predicted help, less tiredness, takes the stage."""
        config, places = self.config, 1 + self.config.thoughts
        guess = self.predict(state)
        on = functional.one_hot(state.stage, places)[:, 1:].bool()
        tired = torch.where(
            on,
            config.tired_kept * state.tired + (config.tiring if knobs.tiring else 0.0),
            config.rested_kept * state.tired,
        )
        strength = guess.detach() - tired
        if knobs.shuffled:
            strength = strength.roll(1, 0)
        strength = torch.cat([strength.new_zeros(len(strength), 1), strength], 1)
        holding = config.hold * functional.one_hot(state.stage, places)
        holding[:, NOBODY] = 0.0
        stage = (strength + holding).argmax(1)
        if not knobs.feeding:
            stage = torch.full_like(stage, NOBODY)
        if knobs.explore > 0:
            free = torch.rand(len(stage)) < knobs.explore
            stage = torch.where(free, torch.randint(0, places, stage.shape), stage)
        return state._replace(energy=guess, tired=tired, stage=stage)

    def looked_ahead(self, state: State) -> torch.Tensor:
        """Return each thought's guesses of the coming letters, from its voice alone."""
        voices = self.heard(state)[0][:, 1:, None]
        hidden = functional.gelu(voices + self.marker)
        return functional.log_softmax(self.intuition.say(hidden), dim=-1)

    def letter(
        self, context: Context, place: int, letter: torch.Tensor, state: State, knobs: Knobs
    ) -> tuple[State, Step]:
        """Learn from the letter just revealed, choose who speaks, think about the next one."""
        with torch.no_grad():
            dopamine = self.reward(state, letter, knobs)
            state = state._replace(surprise=self.felt(state, letter))
        state = self.choose(state, dopamine, knobs)
        state, (said, sure, ran) = self.ponder(context, place, state)
        batch = torch.arange(len(letter))
        best = sure.masked_fill(~ran, -1.0).argmax(0)
        candidates = said[best, batch]
        mine = (said[:, batch, state.stage], sure, ran, candidates[batch, state.stage])
        step = StepThree(
            *mine, candidates, state.stage, state.energy, state.tired, dopamine,
            self.looked_ahead(state),
        )
        return state._replace(expected=candidates.detach()), step
