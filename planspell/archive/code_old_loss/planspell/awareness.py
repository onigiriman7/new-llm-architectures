"""Awareness: remember what happened, predict the bits each choice would save, and choose."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from planspell.model_config import ACTIVITY, MAX_WORD_POSITION, SCALARS, WAIT, ModelConfig

HIDDEN = 64
CHOICES = 2  # attend, reason


@dataclass
class Signals:
    """What awareness sees at one tick. Everything here comes from bytes already read."""

    scalars: torch.Tensor  # batch, time, SCALARS
    position: torch.Tensor  # batch, time, one-hot word position
    activity: torch.Tensor  # batch, time, 3 * ACTIVITY


def word_position(text: torch.Tensor) -> torch.Tensor:
    """Return how many bytes into its word every byte is, up to MAX_WORD_POSITION."""
    letter = ((text >= 65) & (text <= 90)) | ((text >= 97) & (text <= 122))
    digit = (text >= 48) & (text <= 57)
    inside = letter | digit | ((text >= 0x80) & (text <= 0xBF))
    steps = torch.arange(text.shape[1], device=text.device).expand_as(text)
    last_space = torch.cummax(torch.where(inside, torch.full_like(steps, -1), steps), dim=1).values
    return torch.clamp(steps - last_space, max=MAX_WORD_POSITION)


class Awareness(nn.Module):
    """A small network that predicts how many bits attending or reasoning would save."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the memory and the network."""
        super().__init__()
        self.config = config
        self.project = nn.ModuleList(
            [nn.Linear(config.width, ACTIVITY) for _ in range(2)]
            + [nn.Linear(config.plan_width, ACTIVITY)]
        )
        summary = SCALARS + 3 * ACTIVITY
        inputs = summary + MAX_WORD_POSITION + 1 + 3 * ACTIVITY
        inputs += SCALARS * config.short_memory
        inputs += len(config.decays) * summary
        layers = [nn.Linear(inputs, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, CHOICES)]
        self.network = nn.Sequential(*layers)

    def activity(
        self, trunk: torch.Tensor, state: torch.Tensor, plan: torch.Tensor
    ) -> torch.Tensor:
        """Summarise the three parts without letting awareness change them."""
        parts = [layer(part.detach()) for layer, part in zip(self.project, (trunk, state, plan))]
        return torch.cat(parts, dim=-1)

    def features(self, signals: Signals) -> torch.Tensor:
        """Add short-term and long-term memory to the current signals."""
        scalars, activity = signals.scalars.detach(), signals.activity
        summary = torch.cat([scalars, activity], dim=-1)
        lagged = [_shift(scalars, lag) for lag in range(1, self.config.short_memory + 1)]
        recent = _moving_mean(activity, self.config.short_memory)
        slow = [_running_average(summary, decay) for decay in self.config.decays]
        return torch.cat([summary, signals.position, *lagged, recent, *slow], dim=-1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return the predicted bits saved by attending and by reasoning."""
        return self.network(features)


def feature_groups(config: ModelConfig) -> dict[str, slice]:
    """Return which columns of the features belong to which kind of information."""
    sizes = {
        "signals": SCALARS,
        "activity": 3 * ACTIVITY,
        "position": MAX_WORD_POSITION + 1,
        "short_signals": SCALARS * config.short_memory,
        "short_activity": 3 * ACTIVITY,
        "long_memory": len(config.decays) * (SCALARS + 3 * ACTIVITY),
    }
    groups, start = {}, 0
    for name, size in sizes.items():
        groups[name] = slice(start, start + size)
        start += size
    return groups


def _shift(values: torch.Tensor, lag: int) -> torch.Tensor:
    """Move values later in time by a number of steps, filling with zeros."""
    return functional.pad(values, (0, 0, lag, 0))[:, : values.shape[1]]


def _moving_mean(values: torch.Tensor, width: int) -> torch.Tensor:
    """Average the last few steps, the current one included."""
    padded = functional.pad(values.transpose(1, 2), (width - 1, 0))
    return functional.avg_pool1d(padded, width, stride=1).transpose(1, 2)


def _running_average(values: torch.Tensor, decay: float) -> torch.Tensor:
    """Average all earlier steps with weights that fade by a fixed factor per step."""
    time = values.shape[1]
    steps = torch.arange(time, device=values.device)
    ages = (steps[:, None] - steps).to(values.dtype)
    kernel = torch.tril((1 - decay) * decay ** ages.clamp(min=0))
    return torch.einsum("ts,bsc->btc", kernel, values)


@dataclass(frozen=True)
class Policy:
    """How choices are made: by chance, or by awareness with a price per unit of compute."""

    probabilities: tuple[float, float, float]  # chance of wait, attend, reason when exploring
    use_awareness: bool = False
    price: float = 0.0  # bits per unit of compute a choice must beat
    exploration: float = 0.0  # share of choices made by chance even when awareness decides
    allow: tuple[bool, bool] = (True, True)  # may attend, may reason

    def choose(self, values: torch.Tensor, costs: torch.Tensor) -> torch.Tensor:
        """Return the choice for every byte: wait, attend or reason."""
        chances = values.new_tensor(self.probabilities).expand(*values.shape[:2], 3)
        random = torch.multinomial(chances.reshape(-1, 3), 1).view(values.shape[:2])
        if not self.use_awareness:
            return random
        worth = values / costs
        allowed = torch.tensor(self.allow, device=values.device)
        worth = torch.where(allowed, worth, torch.full_like(worth, -1e9))
        best, index = worth.max(dim=-1)
        chosen = torch.where(best > self.price, index + 1, torch.full_like(index, WAIT))
        explore = torch.rand(values.shape[:2], device=values.device) < self.exploration
        return torch.where(explore, random, chosen)
