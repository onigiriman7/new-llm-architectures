"""Plans: candidate vectors with a learned reach, written at some bytes and read at later ones."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from planspell.model_config import ModelConfig
from planspell.plain_model import BYTE_VALUES

USABLE_REACH = 0.5
START_HAZARD = 2.0
EMPTY = -1e4


@dataclass
class Plans:
    """The latest plan written at every position; exists marks where there is one."""

    vectors: torch.Tensor  # batch, time, candidates, plan_width
    prior: torch.Tensor  # batch, time, candidates
    curve: torch.Tensor  # batch, time, candidates, reach
    hazard: torch.Tensor  # the same shape: logits of "still valid one byte further"
    exists: torch.Tensor  # batch, time

    def replaced(self, new: Plans, where: torch.Tensor) -> Plans:
        """Return the plans with new ones put in wherever the mask is true."""
        return Plans(
            torch.where(where[..., None, None], new.vectors, self.vectors),
            torch.where(where[..., None], new.prior, self.prior),
            torch.where(where[..., None, None], new.curve, self.curve),
            torch.where(where[..., None, None], new.hazard, self.hazard),
            self.exists | where,
        )


@dataclass
class Reading:
    """What every byte gets from its active plan."""

    log_probs: torch.Tensor  # plan's guess for the next byte: batch, time, 256
    valid: torch.Tensor  # the plan reaches the next byte
    weights: torch.Tensor  # current weight of each candidate
    feature: torch.Tensor  # batch, time, plan_width
    fit: torch.Tensor  # average log2 probability the plan gave the bytes it has seen
    reach_left: torch.Tensor  # how trusted the plan is at the next byte
    age: torch.Tensor  # bytes since the plan was written
    written_at: torch.Tensor  # position of the active plan, or -1


class PlanWriter(nn.Module):
    """Turn a reasoning state into candidates, starting weights and a reach curve."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the three output layers."""
        super().__init__()
        self.config = config
        self.vectors = nn.Linear(config.width, config.candidates * config.plan_width)
        self.prior = nn.Linear(config.width, config.candidates)
        self.hazard = nn.Linear(config.width, config.candidates * config.reach)
        nn.init.constant_(self.hazard.bias, START_HAZARD)

    def forward(self, state: torch.Tensor) -> Plans:
        """Write one plan at every position."""
        batch, time, _ = state.shape
        shape = (batch, time, self.config.candidates)
        hazard = self.hazard(state).view(*shape, self.config.reach)
        curve = torch.cumprod(torch.sigmoid(hazard), dim=-1)
        vectors = self.vectors(state).view(*shape, self.config.plan_width)
        ones = torch.ones(batch, time, dtype=torch.bool, device=state.device)
        return Plans(vectors, self.prior(state), curve, hazard, ones)

    def empty(self, batch: int, time: int, like: torch.Tensor) -> Plans:
        """Return plans that do not exist."""
        shape = (batch, time, self.config.candidates)
        return Plans(
            like.new_zeros(*shape, self.config.plan_width),
            like.new_zeros(shape),
            like.new_zeros(*shape, self.config.reach),
            like.new_zeros(*shape, self.config.reach),
            torch.zeros(batch, time, dtype=torch.bool, device=like.device),
        )


class PlanSpeller(nn.Module):
    """Spell a plan silently: a guess for the i-th byte after it was written."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the small shared network."""
        super().__init__()
        self.offsets = nn.Embedding(config.reach, config.plan_width)
        self.hidden = nn.Linear(config.plan_width, config.plan_width)
        self.mix = nn.Linear(config.plan_width, config.plan_width)
        self.head = nn.Linear(config.plan_width, BYTE_VALUES)

    def slots(self, vectors: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Return the hidden spelling state; offset is 0 for the first byte after the plan."""
        state = vectors + self.offsets(offset)
        return state + self.mix(functional.gelu(self.hidden(state)))

    def log_probs(self, slots: torch.Tensor) -> torch.Tensor:
        """Return the log probability of every byte."""
        return functional.log_softmax(self.head(slots), dim=-1)


def gather_time(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Pick values[b, index[b, t]] for every batch row and time step."""
    shape = index.shape + values.shape[2:]
    expanded = index.reshape(*index.shape, *[1] * (values.dim() - 2)).expand(shape)
    return torch.gather(values, 1, expanded)


def before(values: torch.Tensor) -> torch.Tensor:
    """Return running sums over time that leave out the current step."""
    total = torch.cumsum(values, dim=1)
    return torch.cat([torch.zeros_like(total[:, :1]), total[:, :-1]], dim=1)


def next_bytes(text: torch.Tensor) -> torch.Tensor:
    """Return the byte after each position; the last one is unknown and set to 0."""
    return torch.cat([text[:, 1:], torch.zeros_like(text[:, :1])], dim=1)


@dataclass(frozen=True)
class ReadLimits:
    """Evaluation-only cuts: how far a plan may be used, and how many candidates."""

    reach: int = 1_000_000
    candidates: int = 1_000_000


NO_LIMITS = ReadLimits()


def read_plans(
    plans: Plans, speller: PlanSpeller, text: torch.Tensor, limits: ReadLimits = NO_LIMITS
) -> Reading:
    """Find each byte's active plan, reweight its candidates and spell the next byte."""
    time = text.shape[1]
    steps = torch.arange(time, device=text.device).expand_as(text)
    marked = torch.where(plans.exists, steps, torch.full_like(steps, -1))
    written = torch.cummax(marked, dim=1).values
    source, age = written.clamp(min=0), steps - written
    horizon = plans.curve.shape[-1]
    offset = (steps - source).clamp(max=horizon - 1)
    covered = (written >= 0) & (steps - source < min(horizon, limits.reach))
    curve = torch.gather(
        gather_time(plans.curve, source), 3, offset[..., None, None].expand(*plans.prior.shape, 1)
    ).squeeze(-1)
    active = covered[..., None] & (curve >= USABLE_REACH)
    active[..., limits.candidates :] = False
    vectors = gather_time(plans.vectors, source)
    slots = speller.slots(vectors, offset[..., None].expand(plans.prior.shape))
    log_probs = speller.log_probs(slots)
    known = (steps < time - 1) & covered
    spelled = (slots, log_probs, curve)
    return _combine(plans, spelled, (active, known), (source, written, age), text)


def _combine(
    plans: Plans,
    spelled: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    masks: tuple[torch.Tensor, torch.Tensor],
    places: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    text: torch.Tensor,
) -> Reading:
    """Reweight candidates by how well they spelled the bytes since the plan was written."""
    slots, log_probs, curve = spelled
    active, known = masks
    source, written, age = places
    wanted = next_bytes(text)[..., None, None].expand(*active.shape, 1)
    heard = log_probs.gather(-1, wanted).squeeze(-1)
    heard = heard * known[..., None]
    evidence = before(heard) - gather_time(before(heard), source)
    scores = gather_time(plans.prior, source) + evidence
    scores = torch.where(active, scores, torch.full_like(scores, EMPTY))
    weights = torch.softmax(scores, dim=-1)
    valid = active.any(dim=-1)
    log_weights = torch.log(weights.clamp(min=1e-30))
    joint = torch.logsumexp(log_weights[..., None] + log_probs, dim=2)
    heard_mix = torch.logsumexp(log_weights + heard, dim=-1) * known
    since = before(heard_mix) - gather_time(before(heard_mix), source)
    fit = since / age.clamp(min=1) / torch.log(torch.tensor(2.0, device=text.device))
    feature = (weights[..., None] * slots).sum(dim=2) * valid[..., None]
    reach_left = (weights * curve).sum(dim=-1) * valid
    return Reading(joint, valid, weights, feature, fit * valid, reach_left, age, written)
