"""Train the four-block model on a small set, and a plain model on the same bytes for reference.

Exploratory: one seed, no tuning. Everything inside the model is logged every 10 steps. Nothing here
can show an advantage; it shows how the model runs. Text comes from train; scores are on dev-A.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, replace
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from planspell.dataset import load_split
from planspell.four_blocks import FourBlocks, FourBlocksConfig
from planspell.four_blocks_loss import Costs, letter_costs, training_loss
from planspell.paths import PROJECT, RUNS
from planspell.plain_model import PlainTransformer
from planspell.run_files import write_json

CONFIG = FourBlocksConfig(context=64)
SEED, BATCH, STEPS, RATE = 0, 32, 1100, 1e-3
WARMUP, LOG_EVERY, PLAIN_LAYERS = 50, 10, 4
THREADS = 4
RESULTS = PROJECT / "sessions" / "four_blocks" / "results"
BLOCKS = {
    "attention": ("token", "position", "layers", "norm", "lookup", "attended"),
    "reason": ("reason",),
    "intuition": ("intuition",),
    "awareness": ("awareness",),
}


def sample(text: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
    """Return random windows of the training text."""
    starts = rng.integers(0, len(text) - CONFIG.context, size=BATCH)
    windows = np.stack([np.asarray(text[i : i + CONFIG.context]) for i in starts])
    return torch.from_numpy(windows.astype(np.int64))


def rate_at(step: int) -> float:
    """Warm up, then follow a cosine down to a tenth."""
    if step < WARMUP:
        return RATE * (step + 1) / WARMUP
    part = (step - WARMUP) / (STEPS - WARMUP)
    return RATE * (0.1 + 0.45 * (1 + math.cos(math.pi * part)))


def block_gradients(model: nn.Module) -> dict[str, float]:
    """Return the size of the learning signal of each block."""
    sizes = {}
    for name, parts in BLOCKS.items():
        squares = [
            weight.grad.pow(2).sum()
            for key, weight in model.named_parameters()
            if key.split(".")[0] in parts and weight.grad is not None
        ]
        sizes[f"gradient_{name}"] = float(torch.stack(squares).sum().sqrt())
    return sizes


def measure(letters: list[Any], text: torch.Tensor) -> dict[str, float]:
    """Return what happened inside one batch."""
    costs = letter_costs(letters, text)
    think = torch.stack([letter.think for letter in letters])
    sizes = torch.stack([letter.sizes for letter in letters]).mean(dim=(0, 1))
    names = ("neuron_size", "synchrony_size", "push_size", "change_size")
    notes = {
        "answer_bits": float(costs.answer.detach().mean()),
        "best_tick_bits": float(costs.best.detach().mean()),
        "first_tick_bits": float(costs.first.detach().mean()),
        "ticks": float(costs.ticks.float().mean()),
        "confidence": float(costs.confidence.detach().mean()),
        "think": float(think.detach().mean()),
        "think_spread": float(think.detach().std()),
    }
    notes.update({name: float(size) for name, size in zip(names, sizes)})
    return notes


def train_four_blocks(
    name: str,
    loss_of: Callable[[Costs], torch.Tensor],
    config: FourBlocksConfig = CONFIG,
    seed: int = SEED,
) -> FourBlocks:
    """Train the model and write runs/<name>/."""
    torch.manual_seed(seed)
    model, rng, text = FourBlocks(config), np.random.default_rng(seed), load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with (folder / "log.jsonl").open("w") as log:
        for step in range(STEPS):
            batch = sample(text, rng)
            optimizer.param_groups[0]["lr"] = rate_at(step)
            letters = model(batch)
            loss = loss_of(letter_costs(letters, batch))
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError(f"the loss stopped being a number at step {step}")
            optimizer.zero_grad()
            loss.backward()
            notes = block_gradients(model) if step % LOG_EVERY == 0 else {}
            total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % LOG_EVERY == 0 or step == STEPS - 1:
                seconds = round(time.time() - began, 1)
                record = {"step": step, "sec": seconds, **measure(letters, batch)}
                log.write(json.dumps({**record, **notes, "gradient_total": float(total)}) + "\n")
                log.flush()
                print(step, round(record["answer_bits"], 3), round(record["ticks"], 2), flush=True)
    torch.save(model.state_dict(), folder / "model.pt")
    return model


def train_plain(seed: int = SEED) -> float:
    """Train a plain model on the same windows and return its dev-A bits."""
    torch.manual_seed(seed)
    model = PlainTransformer(PLAIN_LAYERS, CONFIG.context)
    rng, text = np.random.default_rng(seed), load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    for step in range(STEPS):
        batch = sample(text, rng)
        optimizer.param_groups[0]["lr"] = rate_at(step)
        logits = model(batch)[:, :-1].reshape(-1, 256)
        loss = nn.functional.cross_entropy(logits, batch[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    with torch.no_grad():
        windows = dev_windows()
        logits = model(windows)[:, :-1].reshape(-1, 256)
        bits = nn.functional.cross_entropy(logits, windows[:, 1:].reshape(-1)) / math.log(2)
    return float(bits)


def dev_windows() -> torch.Tensor:
    """Return the dev-A windows used for every score."""
    text = np.asarray(load_split("val")[: 256 * CONFIG.context]).astype(np.int64)
    return torch.from_numpy(text.reshape(-1, CONFIG.context))


def main() -> None:
    """Run both and save a summary."""
    torch.set_num_threads(THREADS)
    plain = train_plain()
    print("plain", round(plain, 3), flush=True)
    model = train_four_blocks("F_small", training_loss)
    summary = {
        "config": asdict(CONFIG),
        "steps": STEPS,
        "batch": BATCH,
        "bytes_seen": STEPS * BATCH * CONFIG.context,
        "plain_layers": PLAIN_LAYERS,
        "plain_dev_a_bits": plain,
        "parameters": sum(weight.numel() for weight in model.parameters()),
    }
    write_json(RESULTS / "run.json", summary)


def with_threshold(model: FourBlocks, threshold: float) -> None:
    """Change how confident the model must be before it emits."""
    model.config = replace(model.config, threshold=threshold)
