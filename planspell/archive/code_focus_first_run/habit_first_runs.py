"""Learn habits first, then reasoning on top, in cycles; and the same model thinking all along.

The long run the user described: intuition learns alone, then everything learns with reasoning and
awareness switched on, for three cycles. Two other runs use the same model but think from the start,
with memory off and on. 10,000 steps each, seed 0, the same bytes as the plain run L_plain (1.939).

Limits set before running (dev-A bits):
1. Habits can read: after phase 1, habits are within 0.20 of plain at step 4000 (2.181).
2. Reasoning helps: the final answer is at least 0.05 below the best habit score of the same run.
3. Habits first helps: the final answer is at least 0.1 below the memory-on run without cycles.
4. Memory helps: thinking from the start, memory on is at least 0.1 below memory off.
One seed, so each answer is a lead and not a proof. Nothing was tuned on these runs; the base
(shortcut, small start) was chosen in habit_trial. A stopped run continues from its checkpoint.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import nn

from planspell.dataset import load_split
from planspell.focus_blocks import FocusBlocks, FocusConfig
from planspell.four_blocks import LOG2
from planspell.four_blocks_loss import Costs, answer_only_loss, letter_costs
from planspell.paths import RUNS
from sessions.four_blocks.habit_trial import habit_loss
from sessions.four_blocks.long_runs import LOG_EVERY, SCORE_EVERY, STEPS, rate_at, restore, save
from sessions.four_blocks.small_run import (
    CONFIG,
    RATE,
    THREADS,
    block_gradients,
    dev_windows,
    measure,
    sample,
)

SEED = 0
BASE = FocusConfig(context=CONFIG.context, pick=True, shortcut=True, small_start=True)
CYCLES = [(4000, "habit"), (5500, "think"), (6500, "habit"), (7750, "think"), (8750, "habit")]
CYCLES.append((STEPS, "think"))  # each entry: the phase lasts until this step
ALWAYS = [(STEPS, "think")]
RUN_PLANS = {
    "H_cycles": (replace(BASE, memory=True), CYCLES),
    "H_memory_off": (replace(BASE, memory=False), ALWAYS),
    "H_memory_on": (replace(BASE, memory=True), ALWAYS),
}


def phase_at(plan: list[tuple[int, str]], step: int) -> str:
    """Return what is being learned at this step."""
    return next(kind for end, kind in plan if step < end)


@torch.no_grad()
def dev_notes(model: FocusBlocks, windows: torch.Tensor) -> dict[str, float]:
    """Return dev-A scores: habits alone, and thinking."""
    parts = [(letter_costs(model(t), t), float(habit_loss(model, t))) for t in windows.split(32)]
    costs = Costs(*[torch.cat(values) for values in zip(*[part[0] for part in parts])])
    return {
        "dev_habit_bits": sum(part[1] for part in parts) / len(parts) / LOG2,
        "dev_bits": float(costs.answer.mean()),
        "dev_first_tick_bits": float(costs.first.mean()),
        "dev_best_tick_bits": float(costs.best.mean()),
        "dev_ticks": float(costs.ticks.float().mean()),
        "dev_confidence": float(costs.confidence.mean()),
    }


def update(
    model: FocusBlocks, optimizer: torch.optim.Optimizer, batch: torch.Tensor, phase: str
) -> dict[str, float]:
    """Take one training step and return the notes (measured here, logged only when wanted)."""
    letters: list[Any] = []
    if phase == "habit":
        loss = habit_loss(model, batch)
    else:
        letters = model(batch)
        loss = answer_only_loss(letter_costs(letters, batch))
    if not math.isfinite(float(loss.detach())):
        raise FloatingPointError("the loss stopped being a number")
    optimizer.zero_grad()
    loss.backward()
    notes = {"train_bits": float(loss.detach()) / LOG2}
    if letters:
        notes.update(measure(letters, batch))
        notes.update(block_gradients(model))
    notes["gradient_total"] = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    return notes


def train(name: str) -> None:
    """Train one run, or continue it."""
    config, plan = RUN_PLANS[name]
    torch.manual_seed(SEED)
    model, rng, text = FocusBlocks(config), np.random.default_rng(SEED), load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    folder, windows, began = RUNS / name, dev_windows(), time.time()
    folder.mkdir(parents=True, exist_ok=True)
    start = restore(folder, model, optimizer, rng)
    with (folder / "log.jsonl").open("a") as log:
        for step in range(start, STEPS):
            optimizer.param_groups[0]["lr"] = rate_at(step)
            phase = phase_at(plan, step)
            notes = update(model, optimizer, sample(text, rng), phase)
            done = step + 1
            if done % SCORE_EVERY == 0:
                notes.update(dev_notes(model, windows))
                rest = {"optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state}
                save(folder, done, model, rest)
                shown = [round(notes[k], 3) for k in ("dev_habit_bits", "dev_bits", "dev_ticks")]
                print(name, done, phase, *shown, flush=True)
            if step % LOG_EVERY == 0 or done % SCORE_EVERY == 0:
                record = {"step": done, "phase": phase, "sec": round(time.time() - began, 1)}
                log.write(json.dumps({**record, **notes}) + "\n")
                log.flush()
    torch.save(model.state_dict(), folder / "model.pt")


def main() -> None:
    """Train every run that is not finished, the described one first."""
    torch.set_num_threads(THREADS)
    for name in RUN_PLANS:
        if not (RUNS / name / "model.pt").exists():
            train(name)
