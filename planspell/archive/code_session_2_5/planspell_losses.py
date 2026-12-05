"""The losses of PlanSpell, and the numbers that describe each one."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch.nn import functional

from planspell.model_config import ATTEND, REASON, ModelConfig
from planspell.plain_model import BYTE_VALUES
from planspell.planspell_model import LOG2, Output, PlanSpell
from planspell.plan_learning import PlanSettings, plan_learning_loss

GAIN_LIMIT = 5.0  # bits; keeps one odd byte from dominating what awareness learns
KINDS = {"attend": (ATTEND, 0), "reason": (REASON, 1)}


@dataclass(frozen=True)
class LossWeights:
    """How much each extra loss counts."""

    quick: float = 0.3
    plan: float = 0.1
    awareness: float = 0.1
    plan_samples: int = 32
    detailed: bool = True  # also measure how well awareness predicts


@dataclass
class LossParts:
    """The total loss and everything measured on the way."""

    total: torch.Tensor
    notes: dict[str, float] = field(default_factory=dict)


def byte_costs(output: Output, text: torch.Tensor) -> torch.Tensor:
    """Return the bits paid for every byte but the first, from the final spelling."""
    logits = output.logits[:, :-1].reshape(-1, BYTE_VALUES)
    loss = functional.cross_entropy(logits, text[:, 1:].reshape(-1), reduction="none")
    return loss.view(text.shape[0], -1) / LOG2


def attend_gain(output: Output, tick: int) -> torch.Tensor:
    """Return the bits saved on each byte by the work of one tick."""
    return output.guesses[tick].cost - output.guesses[tick + 1].cost


def reason_gain(output: Output) -> torch.Tensor:
    """Return the bits saved by each written plan over having no plan, summed over its reach."""
    last = output.guesses[-1]
    owner = output.reading.written_at
    saved = (last.cost_state - last.cost) * output.reading.valid * (owner >= 0)
    saved = torch.cat([saved[:, :-1], torch.zeros_like(saved[:, :1])], dim=1)
    return torch.zeros_like(saved).scatter_add(1, owner.clamp(min=0), saved)


def awareness_loss(output: Output, detailed: bool) -> LossParts:
    """Teach awareness to predict the bits saved, on the choices that were made."""
    parts = LossParts(output.logits.new_zeros(()))
    plan_gain = reason_gain(output).detach()
    for tick, record in enumerate(output.ticks):
        for name, (kind, column) in KINDS.items():
            chosen = (record.action == kind).float()
            chosen = torch.cat([chosen[:, :-1], torch.zeros_like(chosen[:, :1])], dim=1)
            gain = attend_gain(output, tick).detach() if kind == ATTEND else plan_gain
            wanted = gain.clamp(-GAIN_LIMIT, GAIN_LIMIT)
            predicted = record.values[..., column]
            errors = functional.huber_loss(predicted, wanted, reduction="none")
            parts.total = parts.total + (errors * chosen).sum() / chosen.sum().clamp(min=1.0)
            if detailed and float(chosen.sum()) > 2:
                taken = chosen > 0
                parts.notes[f"{name}_gain_tick{tick}"] = float(wanted[taken].mean())
                together = correlation(predicted.detach()[taken], wanted[taken])
                parts.notes[f"{name}_corr_tick{tick}"] = together
    return parts


def correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    """Return the Pearson correlation of two sets of numbers."""
    if len(first) < 3 or float(first.std()) == 0 or float(second.std()) == 0:
        return 0.0
    return float(torch.corrcoef(torch.stack([first.float(), second.float()]))[0, 1])


def total_loss(
    model: PlanSpell, output: Output, text: torch.Tensor, weights: LossWeights, phase: int
) -> LossParts:
    """Add up the losses that are active in a phase."""
    final = byte_costs(output, text).mean()
    quick = torch.stack([guess.cost[:, :-1].mean() for guess in output.guesses]).mean()
    parts = LossParts(LOG2 * final + weights.quick * LOG2 * quick)
    parts.notes.update(final_bits=float(final.detach()), quick_bits=float(quick.detach()))
    if phase >= 2:
        settings = PlanSettings(weights.plan_samples, model.unigram, plan_margin(model.config))
        written = [plan_learning_loss(p, model.speller, text, settings) for p in output.written]
        spelling = torch.stack([part.spelling for part in written]).mean()
        reach = torch.stack([part.reach for part in written]).mean()
        parts.total = parts.total + weights.plan * (spelling + reach)
        parts.notes["plan_spelling_loss"] = float(spelling.detach())
        parts.notes["plan_reach_loss"] = float(reach.detach())
    if phase >= 1:
        aware = awareness_loss(output, weights.detailed)
        parts.total = parts.total + weights.awareness * aware.total
        parts.notes["awareness_loss"] = float(aware.total.detach())
        parts.notes.update(aware.notes)
    return parts


def plan_margin(config: ModelConfig) -> float:
    """Return the margin, in nats, that a plan must beat plain byte frequencies by."""
    return config.margin_bits * math.log(2)
