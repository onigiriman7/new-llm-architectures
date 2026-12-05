"""Session 2.5a: settle settings inside trained models, without retraining. Scored on dev-A.

Every row uses the same 512-byte windows, so differences between rows are paired. The first quarter
of the windows sets the price of compute; the rest are scored.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

from planspell.awareness import Policy
from planspell.compute_cost import mean_units
from planspell.dataset import load_split
from planspell.model_config import ModelConfig
from planspell.paths import PROJECT, RUNS
from planspell.planspell_evaluation import Scores, evaluate, paired_difference, windows_of
from planspell.planspell_model import PlanSpell
from planspell.planspell_training import unigram_log_probs
from planspell.plans import ReadLimits
from planspell.run_files import read_json, write_json
from planspell.training import pick_device

WINDOWS, PRICING_WINDOWS = 480, 120
BUDGETS = [4.6, 4.8, 5.0, 5.5, 6.0]
PRICE_STEPS = 12
RESULTS = PROJECT / "sessions" / "session_2_5_design" / "results"
NEVER = Policy((1.0, 0.0, 0.0))


def load_run(name: str) -> PlanSpell:
    """Load a finished run."""
    meta = read_json(RUNS / name / "result.json")["meta"]
    settings = dict(meta["model"])
    settings["decays"] = tuple(settings["decays"])
    model = PlanSpell(ModelConfig(**settings))
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    device = pick_device()
    model.unigram = unigram_log_probs(device)
    return model.to(device)


def learned(price: float, allow: tuple[bool, bool] = (True, True)) -> Policy:
    """Return the policy in which awareness decides at a price."""
    return Policy((0.5, 0.25, 0.25), True, price, 0.0, allow)


def units(scores: Scores, config: ModelConfig) -> float:
    """Return the average units per byte."""
    return mean_units(config, scores.choices)


def find_price(model: PlanSpell, windows: np.ndarray, budget: float) -> float:
    """Search for the price at which awareness spends the budget."""
    low, high = -4.0, 4.0
    for _ in range(PRICE_STEPS):
        middle = (low + high) / 2
        spent = units(evaluate(model, windows, learned(middle), pick_device()), model.config)
        low, high = (middle, high) if spent > budget else (low, middle)
    return high


def describe(scores: Scores, base: Scores, config: ModelConfig) -> dict[str, Any]:
    """Return the numbers of one row, with the saving over a base row."""
    saved, error = paired_difference(scores, base)
    return {
        "bits": scores.bits,
        "units": units(scores, config),
        "attends_per_byte": float(scores.attends.mean()),
        "reasons_per_byte": float(scores.reasons.mean()),
        "plan_valid_share": float(scores.plan_valid.mean()),
        "reach_when_valid": float(scores.reach[scores.plan_valid > 0].mean()),
        "saved_vs_base": saved,
        "saved_error": error,
    }


def sweep(model: PlanSpell) -> dict[str, Any]:
    """Run every evaluation-only check on one model."""
    device, config = pick_device(), model.config
    validation = load_split("val")
    pricing = windows_of(validation, 0, PRICING_WINDOWS)
    windows = windows_of(validation, PRICING_WINDOWS * config.context, WINDOWS - PRICING_WINDOWS)
    prices = {budget: find_price(model, pricing, budget) for budget in BUDGETS}
    idle = evaluate(model, windows, NEVER, device)
    default_price = prices[5.0]
    default = evaluate(model, windows, learned(default_price), device)
    report: dict[str, Any] = {"prices": {str(k): v for k, v in prices.items()}}
    report["no_thinking"] = describe(idle, idle, config)
    report["learned_at_budget_5"] = describe(default, idle, config)
    report["budgets"] = budget_rows(model, windows, prices, default)
    report["ticks"] = tick_rows(model, windows, default_price, default)
    report["reach"] = reach_rows(model, windows, default_price, default)
    report["candidates"] = candidate_rows(model, windows, default_price, default)
    report["kinds"] = kind_rows(model, windows, default_price, default)
    return report


def budget_rows(
    model: PlanSpell, windows: np.ndarray, prices: dict[float, float], default: Scores
) -> dict[str, Any]:
    """Score awareness at several budgets."""
    return {
        str(budget): describe(
            evaluate(model, windows, learned(price), pick_device()), default, model.config
        )
        for budget, price in prices.items()
    }


def tick_rows(
    model: PlanSpell, windows: np.ndarray, price: float, default: Scores
) -> dict[str, Any]:
    """Score the model with fewer ticks allowed."""
    rows = {}
    for ticks in range(model.config.ticks + 1):
        model.active_ticks = ticks
        scored = evaluate(model, windows, learned(price), pick_device())
        rows[str(ticks)] = describe(scored, default, model.config)
    model.active_ticks = model.config.ticks
    return rows


def reach_rows(
    model: PlanSpell, windows: np.ndarray, price: float, default: Scores
) -> dict[str, Any]:
    """Score the model with plans cut to a fixed reach; 0 removes them."""
    rows = {}
    for reach in (0, 1, 2, 4, 8, 16):
        model.limits = ReadLimits(reach=reach)
        scored = evaluate(model, windows, learned(price), pick_device())
        rows[str(reach)] = describe(scored, default, model.config)
    model.limits = ReadLimits()
    return rows


def candidate_rows(
    model: PlanSpell, windows: np.ndarray, price: float, default: Scores
) -> dict[str, Any]:
    """Score the model when plans may use only some candidates."""
    rows = {}
    for count in range(1, model.config.candidates + 1):
        model.limits = ReadLimits(candidates=count)
        scored = evaluate(model, windows, learned(price), pick_device())
        rows[str(count)] = describe(scored, default, model.config)
    model.limits = ReadLimits()
    return rows


def kind_rows(
    model: PlanSpell, windows: np.ndarray, price: float, default: Scores
) -> dict[str, Any]:
    """Score awareness when it may only attend, or only reason, and when choices are random."""
    attends, reasons = float(default.attends.mean()), float(default.reasons.mean())
    share = model.config.ticks
    chance = Policy((1 - (attends + reasons) / share, attends / share, reasons / share))
    policies = {
        "attend_only": learned(price, (True, False)),
        "reason_only": learned(price, (False, True)),
        "random_same_counts": chance,
    }
    rows = {}
    for name, policy in policies.items():
        torch.manual_seed(0)
        scored = evaluate(model, windows, policy, pick_device())
        rows[name] = describe(scored, default, model.config)
    return rows


def main() -> None:
    """Sweep every finished run that has not been swept yet."""
    for folder in sorted(RUNS.glob("P_*")):
        target = RESULTS / f"sweep_{folder.name}.json"
        if not (folder / "result.json").exists() or target.exists():
            continue
        report = sweep(load_run(folder.name))
        write_json(target, report)
        print(folder.name, json.dumps(report["learned_at_budget_5"]))
