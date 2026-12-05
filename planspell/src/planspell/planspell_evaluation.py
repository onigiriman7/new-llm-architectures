"""Score a trained PlanSpell model with any policy, and with parts of it switched off or cut."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from planspell.awareness import Policy
from planspell.dataset import CONTEXT
from planspell.model_config import ATTEND, REASON, WAIT
from planspell.planspell_losses import byte_costs
from planspell.planspell_model import Output, PlanSpell

BATCH = 16
KINDS = {WAIT: "wait", ATTEND: "attend", REASON: "reason"}


@dataclass
class Scores:
    """Per-byte results: cost, how often each kind was chosen, plan state."""

    cost: np.ndarray  # windows, time - 1
    attends: np.ndarray  # number of attend ticks used for each byte
    reasons: np.ndarray
    plan_valid: np.ndarray
    reach: np.ndarray
    plan_gain: np.ndarray

    @property
    def bits(self) -> float:
        """Return the mean bits per byte."""
        return float(self.cost.mean())

    @property
    def choices(self) -> dict[int, float]:
        """Return how many attend and reason ticks were used per byte."""
        return {ATTEND: float(self.attends.mean()), REASON: float(self.reasons.mean())}


def windows_of(text: np.ndarray, start: int, count: int) -> np.ndarray:
    """Return non-overlapping windows of the text."""
    starts = start + np.arange(count) * CONTEXT
    return np.stack([np.asarray(text[i : i + CONTEXT]) for i in starts]).astype(np.int64)


def _columns(output: Output, text: torch.Tensor) -> list[torch.Tensor]:
    """Return what one batch contributes to the scores."""
    none = torch.zeros_like(text)  # with no ticks allowed, nothing was chosen
    actions = torch.stack([none, *[tick.action for tick in output.ticks]])
    last = output.guesses[-1]
    gain = (last.cost_state - last.cost) * output.reading.valid
    return [
        byte_costs(output, text),
        (actions == ATTEND).sum(0)[:, :-1],
        (actions == REASON).sum(0)[:, :-1],
        output.reading.valid[:, :-1],
        output.reading.reach_left[:, :-1],
        gain[:, :-1],
    ]


@torch.no_grad()
def evaluate(model: PlanSpell, windows: np.ndarray, policy: Policy, device: str) -> Scores:
    """Score a model on some windows with a policy."""
    model.eval()
    collected: list[list[np.ndarray]] = [[] for _ in range(6)]
    for first in range(0, len(windows), BATCH):
        text = torch.from_numpy(windows[first : first + BATCH]).to(device)
        for column, values in zip(collected, _columns(model(text, policy), text)):
            column.append(values.float().cpu().numpy())
    model.train()
    return Scores(*[np.concatenate(column) for column in collected])


def paired_difference(better: Scores, base: Scores) -> tuple[float, float]:
    """Return the mean saving in bits per byte and its standard error over windows."""
    saved = (base.cost - better.cost).mean(axis=1)
    return float(saved.mean()), float(saved.std(ddof=1) / math.sqrt(len(saved)))
