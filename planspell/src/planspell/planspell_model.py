"""The PlanSpell model: a trunk, a few thinking ticks chosen by awareness, and a spelling layer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional

from planspell.awareness import Awareness, Policy, Signals, word_position
from planspell.compute_cost import choice_costs
from planspell.model_config import ATTEND, REASON, ModelConfig
from planspell.plain_model import BYTE_VALUES, Block, initialise
from planspell.plans import (
    Plans,
    PlanSpeller,
    PlanWriter,
    ReadLimits,
    Reading,
    next_bytes,
    read_plans,
)
from planspell.thinking import AttendBlock, ReasonBlock

LOG2 = math.log(2)
TINY = 1e-9


@dataclass
class Guess:
    """A quick guess: with the plan, and from the state alone."""

    with_plan: torch.Tensor  # probabilities: batch, time, 256
    state_only: torch.Tensor
    cost: torch.Tensor  # bits paid for the next byte, with the plan
    cost_state: torch.Tensor  # the same without the plan
    disagreement: torch.Tensor  # how far the plan is from the state alone


@dataclass
class Tick:
    """What happened in one tick, kept for learning and for logging."""

    action: torch.Tensor
    values: torch.Tensor
    features: torch.Tensor
    before: Guess
    after: Guess | None = None


@dataclass
class Output:
    """Everything one forward pass produces."""

    logits: torch.Tensor
    ticks: list[Tick]
    plans: Plans
    reading: Reading
    written: list[Plans]
    guesses: list[Guess] = field(default_factory=list)


class PlanSpell(nn.Module):
    """A byte model in which each byte gets a varying number of thinking ticks."""

    def __init__(self, config: ModelConfig) -> None:
        """Create every part."""
        super().__init__()
        self.config = config
        self.unigram = torch.zeros(BYTE_VALUES)
        self.active_ticks = config.ticks  # evaluation may allow fewer
        self.limits = ReadLimits()  # evaluation may cut plans
        self.tok = nn.Embedding(BYTE_VALUES, config.width)
        self.pos = nn.Embedding(config.context, config.width)
        layers = range(config.trunk_layers)
        self.trunk = nn.ModuleList([Block(config.width, config.heads) for _ in layers])
        self.quick_norm = nn.LayerNorm(config.width)
        self.quick_head = nn.Linear(config.width, BYTE_VALUES)
        self.plan_gate = nn.Linear(4, 1)
        self.attend = AttendBlock(config)
        self.reason = ReasonBlock(config)
        self.writer = PlanWriter(config)
        self.speller = PlanSpeller(config)
        self.awareness = Awareness(config)
        self.plan_to_state = nn.Linear(config.plan_width, config.width)
        self.spelling = Block(config.width, config.heads)
        self.final_norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, BYTE_VALUES, bias=False)
        self.head.weight = self.tok.weight
        self.apply(initialise)
        nn.init.constant_(self.writer.hazard.bias, 2.0)
        nn.init.constant_(self.plan_gate.bias, -2.0)

    def read(self, plans: Plans, text: torch.Tensor) -> Reading:
        """Read the active plan of every byte."""
        return read_plans(plans, self.speller, text, self.limits)

    def guess(self, state: torch.Tensor, reading: Reading, text: torch.Tensor) -> Guess:
        """Return the quick guess for the byte after each position."""
        state_only = functional.softmax(self.quick_head(self.quick_norm(state)).float(), dim=-1)
        plan = reading.log_probs.float().exp()
        disagreement = (plan * ((plan + TINY).log() - (state_only + TINY).log())).sum(-1) / LOG2
        sure = state_only.max(-1).values
        hints = torch.stack([reading.fit, reading.reach_left, disagreement, sure], -1)
        share = torch.sigmoid(self.plan_gate(hints)).squeeze(-1) * reading.valid
        mixed = (1 - share[..., None]) * state_only + share[..., None] * plan
        target = next_bytes(text)[..., None]
        cost, cost_state = (
            -(chances.gather(-1, target).squeeze(-1) + TINY).log() / LOG2
            for chances in (mixed, state_only)
        )
        return Guess(mixed, state_only, cost, cost_state, disagreement)

    def signals(
        self,
        guess: Guess,
        reading: Reading,
        states: tuple[torch.Tensor, torch.Tensor],
        text: torch.Tensor,
        tick: int,
    ) -> Signals:
        """Build what awareness sees from bytes already read."""
        surprise = functional.pad(guess.cost, (1, 0))[:, :-1]
        uncertainty = -(guess.with_plan * (guess.with_plan + TINY).log()).sum(-1) / LOG2
        age = torch.where(reading.valid, reading.age, torch.zeros_like(reading.age)).float()
        fraction = torch.full_like(surprise, tick / self.config.ticks)
        parts = (surprise, uncertainty, reading.fit, reading.reach_left, reading.valid.float())
        more = (guess.disagreement * reading.valid, age / self.config.reach, fraction)
        scalars = torch.stack([*parts, *more], dim=-1)
        position = functional.one_hot(word_position(text), 9).to(scalars.dtype)
        activity = self.awareness.activity(states[0], states[1], reading.feature)
        return Signals(scalars, position, activity)

    def forward(self, text: torch.Tensor, policy: Policy) -> Output:
        """Think about every byte, then predict the byte after each position."""
        state = self.tok(text) + self.pos(torch.arange(text.shape[1], device=text.device))
        for block in self.trunk:
            state = block(state)
        trunk, costs = state, text.new_tensor(choice_costs(self.config), dtype=state.dtype)
        plans = self.writer.empty(*text.shape, like=state)
        reading, ticks, written = self.read(plans, text), [], []
        guess = self.guess(state, reading, text)
        guesses = [guess]
        for tick in range(self.active_ticks):
            signals = self.signals(guess, reading, (trunk, state), text, tick)
            features = self.awareness.features(signals)
            values = self.awareness(features)
            action = policy.choose(values.detach(), costs)
            proposed = self.writer(self.reason(state, reading.feature, signals.scalars.detach()))
            written.append(proposed)
            looked = self.attend(state, signals.scalars.detach())
            record = Tick(action, values, features, guess)
            state = torch.where((action == ATTEND)[..., None], looked, state)
            plans = plans.replaced(proposed, action == REASON)
            reading = self.read(plans, text)
            guess = self.guess(state, reading, text)
            record.after = guess
            ticks.append(record)
            guesses.append(guess)
        final = self.spelling(state + self.plan_to_state(reading.feature))
        logits = self.head(self.final_norm(final))
        return Output(logits, ticks, plans, reading, written, guesses)

    def parameter_count(self) -> int:
        """Count the parameters, leaving out the position table."""
        return sum(weight.numel() for weight in self.parameters()) - self.pos.weight.numel()
