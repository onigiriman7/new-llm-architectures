"""Longer training: plain, memory off and memory on, with the answer-only loss. One seed each.

Question: does the gap to the plain model close with more data? Limits set before running:
- Gap = dev-A bits minus the plain model's dev-A bits at the same step (same seed and bytes).
- "Closing": the last gap is at least 0.3 below the gap at step 1000, and at least 0.05 below the
  gap at step 7500. Anything else is reported as "not closing".
- "Memory helps": memory on is at least 0.1 below memory off at the end.
- One seed, so either answer is a lead and not a proof. Both use pick; only memory differs.
A run that is stopped continues from its last checkpoint.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from planspell.dataset import load_split
from planspell.four_blocks import LOG2, FourBlocks
from planspell.four_blocks_loss import answer_only_loss, letter_costs
from planspell.paths import RUNS
from planspell.plain_model import PlainTransformer
from sessions.four_blocks.small_run import (
    CONFIG,
    PLAIN_LAYERS,
    RATE,
    THREADS,
    WARMUP,
    block_gradients,
    dev_windows,
    measure,
    sample,
)

STEPS, SEED = 10000, 0
LOG_EVERY, SCORE_EVERY = 50, 500
RUN_NAMES = ["L_plain", "L_memory_off", "L_memory_on"]  # short ones first


def rate_at(step: int) -> float:
    """Warm up, then follow a cosine down to a tenth over the whole run."""
    if step < WARMUP:
        return RATE * (step + 1) / WARMUP
    part = (step - WARMUP) / (STEPS - WARMUP)
    return RATE * (0.1 + 0.45 * (1 + math.cos(math.pi * part)))


def build(name: str) -> nn.Module:
    """Create one model."""
    if name == "L_plain":
        return PlainTransformer(PLAIN_LAYERS, CONFIG.context)
    return FourBlocks(replace(CONFIG, memory=name == "L_memory_on", pick=True))


def loss_of(model: nn.Module, text: torch.Tensor) -> tuple[torch.Tensor, list[Any]]:
    """Return the loss in nats, and the letters if it is a four-block model."""
    if isinstance(model, PlainTransformer):
        logits = model(text)[:, :-1].reshape(-1, 256)
        return functional.cross_entropy(logits, text[:, 1:].reshape(-1)), []
    letters = model(text)
    return answer_only_loss(letter_costs(letters, text)), letters


@torch.no_grad()
def dev_bits(model: nn.Module, windows: torch.Tensor) -> float:
    """Return the bits per letter on dev-A."""
    parts = [float(loss_of(model, text)[0]) for text in windows.split(32)]
    return sum(parts) / len(parts) / LOG2


def save(folder: Path, step: int, model: nn.Module, rest: dict[str, Any]) -> None:
    """Keep everything needed to continue, replacing the old file only once the new one is whole."""
    state = {"step": step, "model": model.state_dict(), **rest}
    torch.save(state, folder / "checkpoint.tmp")
    (folder / "checkpoint.tmp").replace(folder / "checkpoint.pt")


def restore(
    folder: Path, model: nn.Module, optimizer: torch.optim.Optimizer, rng: np.random.Generator
) -> int:
    """Load the last checkpoint if there is one, and return the next step."""
    if not (folder / "checkpoint.pt").exists():
        return 0
    state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["rng"]
    return int(state["step"])


def update(
    model: nn.Module, optimizer: torch.optim.Optimizer, batch: torch.Tensor, step: int
) -> dict[str, float]:
    """Take one training step; return what happened if this step is logged."""
    optimizer.param_groups[0]["lr"] = rate_at(step)
    loss, letters = loss_of(model, batch)
    if not math.isfinite(float(loss.detach())):
        raise FloatingPointError(f"the loss stopped being a number at step {step}")
    optimizer.zero_grad()
    loss.backward()
    logged = step % LOG_EVERY == 0 or step == STEPS - 1
    notes = {"train_bits": float(loss.detach()) / LOG2} if logged else {}
    if logged and letters:
        notes.update(measure(letters, batch))
        notes.update(block_gradients(model))
    total = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {**notes, "gradient_total": float(total)} if logged else {}


def train(name: str) -> None:
    """Train one model, or continue it."""
    torch.manual_seed(SEED)
    model, rng, text = build(name), np.random.default_rng(SEED), load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    folder, windows, began = RUNS / name, dev_windows(), time.time()
    folder.mkdir(parents=True, exist_ok=True)
    start = restore(folder, model, optimizer, rng)
    with (folder / "log.jsonl").open("a") as log:
        for step in range(start, STEPS):
            notes = update(model, optimizer, sample(text, rng), step)
            done = step + 1
            if done % SCORE_EVERY == 0:
                notes["dev_bits"] = dev_bits(model, windows)
                rest = {"optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state}
                save(folder, done, model, rest)
                print(name, done, round(notes["dev_bits"], 3), flush=True)
            if notes:
                record = {"step": done, "sec": round(time.time() - began, 1), **notes}
                log.write(json.dumps(record) + "\n")
                log.flush()
    torch.save(model.state_dict(), folder / "model.pt")


def main() -> None:
    """Train every model that is not finished."""
    torch.set_num_threads(THREADS)
    for name in RUN_NAMES:
        if not (RUNS / name / "model.pt").exists():
            train(name)
