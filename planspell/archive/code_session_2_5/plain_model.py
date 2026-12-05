"""The plain byte-level transformer used as the baseline."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional

BYTE_VALUES = 256
WIDTH = 192
HEADS = 4
INIT_STD = 0.02


class Block(nn.Module):
    """One transformer layer: causal attention, then an MLP."""

    def __init__(self, width: int, heads: int) -> None:
        """Create the layer."""
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc = nn.Linear(width, 4 * width)
        self.fc_out = nn.Linear(4 * width, width)
        self.heads = heads

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Update every position from itself and earlier positions."""
        batch, length, width = state.shape
        shape = (batch, length, self.heads, width // self.heads)
        parts = self.qkv(self.ln1(state)).split(width, dim=2)
        query, key, value = (part.view(shape).transpose(1, 2) for part in parts)
        mixed = functional.scaled_dot_product_attention(query, key, value, is_causal=True)
        joined = mixed.transpose(1, 2).contiguous().view(batch, length, width)
        state = state + self.proj(joined)
        return state + self.fc_out(functional.gelu(self.fc(self.ln2(state))))


class PlainTransformer(nn.Module):
    """nanoGPT-style model with learned positions and tied output weights."""

    def __init__(self, layers: int, context: int) -> None:
        """Create the model and its initial weights."""
        super().__init__()
        self.tok = nn.Embedding(BYTE_VALUES, WIDTH)
        self.pos = nn.Embedding(context, WIDTH)
        self.blocks = nn.ModuleList([Block(WIDTH, HEADS) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, BYTE_VALUES, bias=False)
        self.head.weight = self.tok.weight
        self.apply(initialise)
        for block in self.blocks:
            for linear in (block.proj, block.fc_out):
                nn.init.normal_(linear.weight, std=INIT_STD / math.sqrt(2 * layers))

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        """Return the logits for the byte after each position."""
        positions = torch.arange(text.shape[1], device=text.device)
        state = self.tok(text) + self.pos(positions)
        for block in self.blocks:
            state = block(state)
        return self.head(self.ln_f(state))

    def parameter_count(self) -> int:
        """Count the parameters, leaving out the position table."""
        return sum(weight.numel() for weight in self.parameters()) - self.pos.weight.numel()


def initialise(module: nn.Module) -> None:
    """Set the starting weights of one submodule."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=INIT_STD)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


def flops_per_byte(layers: int, context: int) -> float:
    """Estimate the forward compute per byte, averaging attention over the context."""
    per_layer = 2 * 12 * WIDTH * WIDTH + 2 * 2 * (context / 2) * WIDTH
    return layers * per_layer + 2 * WIDTH * BYTE_VALUES
