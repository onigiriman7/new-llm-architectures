"""Score a model: bits per byte, and the cost and uncertainty of every byte."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from planspell.dataset import CONTEXT

BITS = math.log(2)
EVALUATION_BATCH = 32


@dataclass
class Scores:
    """Bits paid per byte, with one entry per byte of the text (NaN where not scored)."""

    bits_per_byte: float
    cost: np.ndarray
    entropy: np.ndarray


@torch.no_grad()
def score(model: nn.Module, text: np.ndarray, device: str, start: int, stop: int) -> Scores:
    """Score non-overlapping windows of text[start:stop]; each byte is predicted once."""
    model.eval()
    cost = np.full(len(text), np.nan, dtype=np.float32)
    entropy = np.full(len(text), np.nan, dtype=np.float32)
    total, count = 0.0, 0
    starts = np.arange(start, stop - CONTEXT, CONTEXT)
    for first in range(0, len(starts), EVALUATION_BATCH):
        chosen = starts[first : first + EVALUATION_BATCH]
        windows = np.stack([np.asarray(text[i : i + CONTEXT + 1]) for i in chosen])
        batch = torch.from_numpy(windows.astype(np.int64)).to(device)
        log_probs = functional.log_softmax(model(batch[:, :-1]).float(), dim=-1)
        costs = -log_probs.gather(-1, batch[:, 1:, None]).squeeze(-1) / BITS
        entropies = -(log_probs.exp() * log_probs).sum(-1) / BITS
        total += costs.sum().item()
        count += costs.numel()
        places = (chosen[:, None] + 1 + np.arange(CONTEXT)[None, :]).ravel()
        cost[places] = costs.cpu().numpy().ravel()
        entropy[places] = entropies.cpu().numpy().ravel()
    model.train()
    return Scores(total / count, cost, entropy)
