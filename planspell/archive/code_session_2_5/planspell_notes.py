"""Measurements taken inside PlanSpell while it trains, and warnings about odd behaviour."""

from __future__ import annotations

import math

import torch

from planspell.compute_cost import mean_units
from planspell.model_config import ATTEND, REASON, ModelConfig
from planspell.planspell_model import Output, PlanSpell

GROUPS = {
    "trunk": "trunk",
    "attend": "attend",
    "reason": "reason",
    "writer": "writer",
    "speller": "speller",
    "awareness": "awareness",
    "spelling": "spelling",
}
MAX_GRADIENT_SEEN = 50.0
COLLAPSE = 0.97
UNUSED_PLAN = 0.01


def action_notes(output: Output, config: ModelConfig) -> dict[str, float]:
    """Return how often each choice was made, per tick and in total, and its cost."""
    notes: dict[str, float] = {}
    counts = {ATTEND: 0.0, REASON: 0.0}
    for tick, record in enumerate(output.ticks):
        attend = float((record.action == ATTEND).float().mean())
        reason = float((record.action == REASON).float().mean())
        notes[f"attend_share_tick{tick}"] = attend
        notes[f"reason_share_tick{tick}"] = reason
        counts[ATTEND] += attend
        counts[REASON] += reason
    notes["attends_per_byte"], notes["reasons_per_byte"] = counts[ATTEND], counts[REASON]
    notes["units_per_byte"] = mean_units(config, counts)
    return notes


def plan_notes(output: Output) -> dict[str, float]:
    """Return how plans are used: how far they reach, how sure they are, what they gain."""
    reading, last = output.reading, output.guesses[-1]
    valid = reading.valid.float()
    curve = output.plans.curve
    exists = output.plans.exists.float()
    reach = (curve.sum(-1) * output.plans.prior.softmax(-1)).sum(-1)
    gain = (last.cost_state - last.cost)[:, :-1]
    used = valid[:, :-1]
    top = reading.weights.max(-1).values
    return {
        "plans_written_share": float(exists.mean()),
        "plan_valid_share": float(valid.mean()),
        "soft_reach": float((reach * exists).sum() / exists.sum().clamp(min=1)),
        "plan_gain_bits_per_byte": float((gain * used).mean()),
        "plan_gain_when_used": float((gain * used).sum() / used.sum().clamp(min=1)),
        "top_candidate_weight": float((top * valid).sum() / valid.sum().clamp(min=1)),
        "plan_age": float((reading.age * valid).sum() / valid.sum().clamp(min=1)),
        "plan_fit_bits": float((reading.fit * valid).sum() / valid.sum().clamp(min=1)),
    }


def gradient_notes(model: PlanSpell) -> dict[str, float]:
    """Return the gradient size of each part of the model."""
    notes = {}
    for name, attribute in GROUPS.items():
        weights = getattr(model, attribute).parameters()
        squares = [w.grad.pow(2).sum() for w in weights if w.grad is not None]
        notes[f"gradient_{name}"] = float(torch.stack(squares).sum().sqrt()) if squares else 0.0
    return notes


def warnings(notes: dict[str, float], phase: int) -> list[str]:
    """Return a list of odd things in one set of notes."""
    found = [f"{key} is not a number" for key, value in notes.items() if not math.isfinite(value)]
    found += [
        f"{key} = {value:.1f} is a large gradient"
        for key, value in notes.items()
        if key.startswith("gradient_") and value > MAX_GRADIENT_SEEN
    ]
    if phase >= 2 and notes.get("plan_valid_share", 1.0) < UNUSED_PLAN:
        found.append(f"plans are almost never valid ({notes['plan_valid_share']:.4f})")
    if phase == 3:
        for kind in ("attend", "reason"):
            share = max(notes.get(f"{kind}_share_tick{tick}", 0.0) for tick in range(3))
            if share > COLLAPSE:
                found.append(f"{kind} is chosen for almost every byte ({share:.3f})")
    return found
