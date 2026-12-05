"""The two kinds of extra work: attend (look again, steered by the signals) and reason."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional

from planspell.model_config import SCALARS, ModelConfig
from planspell.plain_model import Block


class AttendBlock(nn.Module):
    """One attention-and-MLP layer whose query is built from the state and the signals."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the layer."""
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.ln1 = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.signal_query = nn.Linear(SCALARS, width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc = nn.Linear(width, 4 * width)
        self.fc_out = nn.Linear(4 * width, width)

    def forward(self, state: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
        """Return the updated state of every position."""
        batch, time, width = state.shape
        shape = (batch, time, self.heads, width // self.heads)
        normal = self.ln1(state)
        query = self.query(normal) + self.signal_query(signals)
        key, value = self.key_value(normal).split(width, dim=2)
        parts = (part.view(shape).transpose(1, 2) for part in (query, key, value))
        mixed = functional.scaled_dot_product_attention(*parts, is_causal=True)
        state = state + self.proj(mixed.transpose(1, 2).contiguous().view(batch, time, width))
        return state + self.fc_out(functional.gelu(self.fc(self.ln2(state))))


class ReasonBlock(nn.Module):
    """One layer that reads the state, the active plan and the signals, to write a plan."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the layer."""
        super().__init__()
        self.plan_in = nn.Linear(config.plan_width, config.width)
        self.signals_in = nn.Linear(SCALARS, config.width)
        self.block = Block(config.width, config.heads)

    def forward(
        self, state: torch.Tensor, plan: torch.Tensor, signals: torch.Tensor
    ) -> torch.Tensor:
        """Return the reasoning state of every position."""
        return self.block(state + self.plan_in(plan) + self.signals_in(signals))
