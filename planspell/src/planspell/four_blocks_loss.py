"""The one loss: half the best tick, half the most confident tick, over the ticks that ran."""

from __future__ import annotations

from typing import NamedTuple

import torch

from planspell.four_blocks import LOG2, Letter

NEVER = 1e9


class Costs(NamedTuple):
    """Bits per letter; each tensor is batch by letter."""

    best: torch.Tensor  # at the cheapest tick that ran (needs the true byte)
    answer: torch.Tensor  # at the most confident tick that ran: this is what is emitted
    first: torch.Tensor  # at the first tick
    ticks: torch.Tensor  # how many ticks ran
    confidence: torch.Tensor  # of the answer


def letter_costs(letters: list[Letter], text: torch.Tensor) -> Costs:
    """Return the bits paid for every byte but the first."""
    log_probs = torch.stack([letter.log_probs for letter in letters[: text.shape[1] - 1]], dim=2)
    ran = torch.stack([letter.ran for letter in letters[: text.shape[1] - 1]], dim=2)
    confidence = torch.stack([letter.confidence for letter in letters[: text.shape[1] - 1]], dim=2)
    target = text[:, 1:][None, :, :, None].expand(len(log_probs), -1, -1, 1)
    bits = -log_probs.gather(-1, target).squeeze(-1) / LOG2
    chosen = confidence.masked_fill(~ran, -1.0).argmax(dim=0, keepdim=True)
    return Costs(
        bits.masked_fill(~ran, NEVER).min(dim=0).values,
        bits.gather(0, chosen)[0],
        bits[0],
        ran.sum(dim=0),
        confidence.gather(0, chosen)[0],
    )


def training_loss(costs: Costs) -> torch.Tensor:
    """Return the loss in nats."""
    return LOG2 * 0.5 * (costs.best + costs.answer).mean()


def answer_only_loss(costs: Costs) -> torch.Tensor:
    """Return the bits of the emitted answer alone, in nats (a diagnostic, not the design)."""
    return LOG2 * costs.answer.mean()
