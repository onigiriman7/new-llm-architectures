"""Every design setting of the PlanSpell model."""

from __future__ import annotations

from dataclasses import dataclass

WAIT, ATTEND, REASON = 0, 1, 2
MAX_WORD_POSITION = 8
SCALARS = 8  # number of single-valued awareness signals
ACTIVITY = 16  # size of each activity summary


@dataclass(frozen=True)
class ModelConfig:
    """Sizes and limits. The defaults are the starting guesses in docs/MODEL.md."""

    width: int = 192
    heads: int = 4
    context: int = 512
    trunk_layers: int = 3
    ticks: int = 3
    candidates: int = 3
    reach: int = 16
    plan_width: int = 64
    short_memory: int = 8
    decays: tuple[float, float] = (0.9, 0.99)
    margin_bits: float = 0.5
