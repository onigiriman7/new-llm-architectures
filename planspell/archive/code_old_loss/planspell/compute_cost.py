"""Count compute per byte, in units of one transformer block, with every overhead included."""

from __future__ import annotations

from dataclasses import dataclass

from planspell.model_config import ATTEND, REASON, ModelConfig
from planspell.plain_model import BYTE_VALUES

AWARENESS_WIDTH = 64


@dataclass(frozen=True)
class ByteCost:
    """Units of compute spent on one byte of each kind."""

    base: float
    wait_decision: float
    attend: float
    reason: float


def block_flops(config: ModelConfig) -> float:
    """Return the forward compute of one transformer block at one byte."""
    return 2 * 12 * config.width**2 + 2 * 2 * (config.context / 2) * config.width


def awareness_flops(config: ModelConfig) -> float:
    """Return the compute of one awareness decision."""
    summary = 8 + 48
    inputs = summary + 9 + 8 * config.short_memory + 48 + 2 * summary
    memory = 4 * len(config.decays) * summary  # running averages cost one update per byte
    projections = 2 * (2 * config.width + config.plan_width) * 16
    return 2 * (inputs * AWARENESS_WIDTH + AWARENESS_WIDTH * 2) + memory + projections


def plan_read_flops(config: ModelConfig) -> float:
    """Return the compute of spelling one byte from all candidates."""
    width = config.plan_width
    per_candidate = 2 * (2 * width * width) + 2 * width * BYTE_VALUES
    return config.candidates * per_candidate + 2 * width * config.width


def quick_guess_flops(config: ModelConfig) -> float:
    """Return the compute of one quick guess from the state."""
    return 2 * config.width * BYTE_VALUES


def byte_cost(config: ModelConfig) -> ByteCost:
    """Return the cost of one byte's base work and of each choice, in blocks."""
    unit = block_flops(config)
    quick, plan, look = quick_guess_flops(config), plan_read_flops(config), awareness_flops(config)
    signals = 2 * 8 * config.width
    writer = 2 * config.width * config.candidates * (config.plan_width + config.reach + 1)
    reason_extra = 2 * (config.plan_width * config.width) + signals + writer
    base = (config.trunk_layers + 1) * unit + 2 * config.width * BYTE_VALUES + quick + plan
    return ByteCost(
        base=base / unit,
        wait_decision=look / unit,
        attend=(unit + signals + quick) / unit,
        reason=(unit + reason_extra + plan) / unit,
    )


def choice_costs(config: ModelConfig) -> list[float]:
    """Return the cost of attending and of reasoning, in blocks."""
    cost = byte_cost(config)
    return [cost.attend, cost.reason]


def mean_units(config: ModelConfig, counts: dict[int, float]) -> float:
    """Return the average units per byte, given the choices made per byte by kind."""
    cost = byte_cost(config)
    decisions = config.ticks * cost.wait_decision
    work = counts.get(ATTEND, 0.0) * cost.attend + counts.get(REASON, 0.0) * cost.reason
    return cost.base + decisions + work
