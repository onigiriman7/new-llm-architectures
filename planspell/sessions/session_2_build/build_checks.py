"""Session 2 checks that need a short training run: does the reach learn, and how fast is a step?

Reach check, fixed in advance: after 300 steps on a mix of repeated text and random bytes, the mean
reach on repeated text must be at least 4 bytes, and at least twice the reach on random bytes.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import torch

from planspell.awareness import Policy
from planspell.compute_cost import byte_cost, mean_units
from planspell.dataset import CONTEXT
from planspell.model_config import ATTEND, REASON, ModelConfig
from planspell.paths import PROJECT
from planspell.planspell_losses import LossWeights, total_loss
from planspell.planspell_model import PlanSpell
from planspell.planspell_training import PlanSpellConfig, Trainer
from planspell.run_files import write_json

SMALL = ModelConfig(width=64, heads=4, context=96, trunk_layers=2, plan_width=32, reach=16)
STEPS, BATCH, RATE = 300, 16, 3e-3
LONGER_STEPS = 1500  # EXPLORATORY: is a short reach just too little training?
MIN_REACH, MIN_RATIO = 4.0, 2.0
RESULTS = PROJECT / "sessions" / "session_2_build" / "results"


def toy_text(batch: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return texts, half running through the alphabet from a random letter and half random.

    The first version repeated a different random cycle in every text. A 300-step model did not
    learn that (4.73 bits, the cost of guessing), so nothing was predictable and the check was void.
    """
    start = torch.randint(0, 26, (batch, 1))
    cycles = 97 + (start + torch.arange(length)) % 26
    noise = torch.randint(97, 123, (batch, length))
    repeated = torch.arange(batch) % 2 == 0
    return torch.where(repeated[:, None], cycles, noise), repeated


def mean_reach(model: PlanSpell, text: torch.Tensor, rows: torch.Tensor) -> float:
    """Return the soft reach of plans written in the later part of the chosen texts."""
    with torch.no_grad():
        output = model(text, Policy((0.0, 0.0, 1.0)))
    plans = output.written[0]
    reach = (plans.curve.sum(-1) * plans.prior.softmax(-1)).sum(-1)
    return float(reach[rows][:, 24:].mean())


def check_reach(steps: int) -> dict[str, Any]:
    """Train a small model on the toy text and compare reach after a number of steps."""
    torch.manual_seed(0)
    model = PlanSpell(SMALL)
    model.unigram = torch.full((256,), float(torch.log(torch.tensor(1 / 26))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE)
    for _ in range(steps):
        text, _ = toy_text(BATCH, SMALL.context)
        output = model(text, Policy((0.4, 0.3, 0.3)))
        parts = total_loss(model, output, text, LossWeights(plan=1.0), 2)
        optimizer.zero_grad()
        parts.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    text, repeated = toy_text(64, SMALL.context)
    long, short = mean_reach(model, text, repeated), mean_reach(model, text, ~repeated)
    passed = long >= MIN_REACH and long >= MIN_RATIO * short
    notes = {name: parts.notes[name] for name in ("plan_spelling_loss", "final_bits")}
    return {"reach_on_repeated": long, "reach_on_random": short, "passed": passed, **notes}


def check_speed() -> dict[str, Any]:
    """Time real training steps in each phase on this machine."""
    config = PlanSpellConfig("speed", 0, max_steps=40)
    trainer = Trainer(config)
    text = torch.randint(97, 123, (config.batch, CONTEXT), device=trainer.device)
    seconds = {}
    for phase, step in (("read", 2), ("reason", 25), ("choose", 39)):
        trainer.step(step, text, False)
        began = time.time()
        for _ in range(4):
            trainer.step(step, text, False)
        seconds[phase] = (time.time() - began) / 4
    return {"seconds_per_step": seconds, "params": trainer.model.parameter_count()}


def describe_compute() -> dict[str, Any]:
    """Return the cost of every choice and what the default budget leaves for thinking."""
    config = ModelConfig()
    cost = byte_cost(config)
    nothing = mean_units(config, {ATTEND: 0.0, REASON: 0.0})
    return {
        "units": vars(cost),
        "units_with_no_thinking": nothing,
        "left_for_thinking_at_budget_5": 5.0 - nothing,
        "attends_per_byte_at_budget_5": (5.0 - nothing) / cost.attend,
        "extra_cost_of_4_candidates": mean_units(replace(config, candidates=4), {}) - nothing,
    }


def main() -> None:
    """Run the checks and save what they found."""
    report = {
        "reach": check_reach(STEPS),
        "reach_longer_exploratory": check_reach(LONGER_STEPS),
        "compute": describe_compute(),
        "speed": check_speed(),
    }
    write_json(RESULTS / "build_checks.json", report)
    for name, part in report.items():
        print(name, part)
