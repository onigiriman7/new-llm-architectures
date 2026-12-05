"""How plans learn: to spell the bytes ahead, and to know how far they can be trusted.

The first version used one loss, sum of s_i * (advantage_i). It had a trivial optimum: reach 0.
Here the two jobs are separate. Spelling is trained on all bytes ahead, with a floor on their
weight, so it never starves. Reach is a yes/no prediction per byte: did the plan beat plain byte
frequencies by the margin, given that it had beaten them at every earlier byte?
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional

from planspell.plans import Plans, PlanSpeller, gather_time

SPELLING_FLOOR = 0.1


@dataclass(frozen=True)
class PlanSettings:
    """How plans are sampled and judged."""

    samples: int
    unigram: torch.Tensor  # log probability of every byte by itself
    margin: float  # nats


@dataclass
class PlanLoss:
    """The two parts of the plan loss."""

    spelling: torch.Tensor
    reach: torch.Tensor


def sample_plans(
    plans: Plans, speller: PlanSpeller, text: torch.Tensor, settings: PlanSettings
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return, for sampled plans, how well each candidate spells each byte ahead.

    Gives the log probability of the true byte minus that of plain frequencies, and the hazard
    logits and priors of the sampled plans.
    """
    batch, time = text.shape
    horizon = plans.curve.shape[-1]
    where = torch.randint(0, time - horizon - 1, (batch, settings.samples), device=text.device)
    offsets = torch.arange(horizon, device=text.device)
    candidates = plans.prior.shape[-1]
    shape = (batch, settings.samples, horizon, candidates)
    vectors = gather_time(plans.vectors, where)[:, :, None, :, :]
    vectors = vectors.expand(*shape, plans.vectors.shape[-1])
    slots = speller.slots(vectors, offsets[None, None, :, None].expand(shape))
    log_probs = speller.log_probs(slots)
    ahead = gather_time(text, (where[..., None] + 1 + offsets).flatten(1))
    ahead = ahead.view(batch, settings.samples, horizon)
    spelled = log_probs.gather(-1, ahead[..., None, None].expand(*shape, 1)).squeeze(-1)
    advantage = spelled - settings.unigram[ahead][..., None]
    hazard = gather_time(plans.hazard, where).transpose(2, 3)
    return advantage, hazard, gather_time(plans.prior, where)


def plan_learning_loss(
    plans: Plans, speller: PlanSpeller, text: torch.Tensor, settings: PlanSettings
) -> PlanLoss:
    """Return the spelling loss and the reach loss of sampled plans, in nats per byte ahead."""
    if text.shape[1] <= plans.curve.shape[-1] + 1:
        nothing = plans.vectors.sum() * 0.0
        return PlanLoss(nothing, nothing)
    advantage, hazard, prior = sample_plans(plans, speller, text, settings)
    survival = torch.cumprod(torch.sigmoid(hazard), dim=2).detach()
    weight = survival.clamp(min=SPELLING_FLOOR)
    joint = functional.log_softmax(prior, dim=-1) + (weight * advantage).sum(dim=2)
    spelling = -torch.logsumexp(joint, dim=-1).mean() / advantage.shape[2]
    responsible = torch.softmax(joint.detach(), dim=-1)[:, :, None, :]
    worked = (advantage.detach() > settings.margin).float()
    earlier = torch.cumprod(torch.cat([torch.ones_like(worked[:, :, :1]), worked[:, :, :-1]], 2), 2)
    at_risk = earlier * responsible
    errors = functional.binary_cross_entropy_with_logits(hazard, worked, reduction="none")
    return PlanLoss(spelling, (errors * at_risk).sum() / at_risk.sum().clamp(min=1.0))
