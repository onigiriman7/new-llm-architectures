"""Train one plain transformer and save its per-byte scores."""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, TextIO

import numpy as np
import torch
from torch.nn import functional

from planspell.dataset import CONTEXT, DEV_B_START, load_split
from planspell.evaluation import BITS, score
from planspell.paths import RUNS
from planspell.plain_model import BYTE_VALUES, PlainTransformer, flops_per_byte
from planspell.run_files import write_json

LOG = logging.getLogger(__name__)
WARMUP_STEPS = 100
FINAL_LR_SHARE = 0.1
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
MAX_GRADIENT = 1.0
LOG_EVERY = 100
CURVE_POINTS = 10
CURVE_WINDOWS = 512


@dataclass(frozen=True)
class TrainingConfig:
    """Everything that defines one run. max_steps is for smoke tests only."""

    name: str
    layers: int
    seed: int
    lr: float
    bytes: int = 20_000_000
    batch: int = 16
    no_dump: bool = False
    max_steps: int = 0

    def steps(self) -> int:
        """Return the number of optimiser steps."""
        return self.max_steps or self.bytes // (self.batch * CONTEXT)


def pick_device() -> str:
    """Use the Mac's GPU when there is one."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def learning_rate(config: TrainingConfig, step: int) -> float:
    """Warm up linearly, then follow a cosine down to a tenth of the peak."""
    steps = config.steps()
    warmup = min(WARMUP_STEPS, steps // 10)
    if step < warmup:
        return config.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return config.lr * (FINAL_LR_SHARE + (1 - FINAL_LR_SHARE) * cosine)


def sample_batch(
    text: np.ndarray, rng: np.random.Generator, batch: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw random windows; the same seed gives the same data for every model."""
    starts = rng.integers(0, len(text) - CONTEXT - 1, size=batch)
    windows = np.stack([np.asarray(text[i : i + CONTEXT + 1]) for i in starts])
    tensor = torch.from_numpy(windows.astype(np.int64)).to(device)
    return tensor[:, :-1], tensor[:, 1:]


def make_optimizer(model: PlainTransformer, lr: float) -> torch.optim.AdamW:
    """Apply weight decay to matrices only."""
    decayed = [weight for weight in model.parameters() if weight.dim() >= 2]
    plain = [weight for weight in model.parameters() if weight.dim() < 2]
    groups = [
        {"params": decayed, "weight_decay": WEIGHT_DECAY},
        {"params": plain, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=BETAS)


def train_step(
    model: PlainTransformer,
    optimizer: torch.optim.AdamW,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Take one optimiser step and return the loss in nats."""
    logits = model(inputs).view(-1, BYTE_VALUES)
    loss = functional.cross_entropy(logits, targets.reshape(-1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRADIENT)
    optimizer.step()
    return loss


def run_steps(config: TrainingConfig, model: PlainTransformer, log: TextIO) -> list[dict[str, Any]]:
    """Run every step, log progress, and return the learning curve."""
    device, steps = pick_device(), config.steps()
    rng = np.random.default_rng(config.seed)
    train, validation = load_split("train"), load_split("val")
    optimizer = make_optimizer(model, config.lr)
    curve_steps = {int(steps * part / CURVE_POINTS) for part in range(1, CURVE_POINTS + 1)}
    curve_stop = DEV_B_START + CURVE_WINDOWS * CONTEXT + 1
    curve: list[dict[str, Any]] = []
    began = time.time()
    for step in range(steps):
        rate = learning_rate(config, step)
        for group in optimizer.param_groups:
            group["lr"] = rate
        loss = train_step(model, optimizer, *sample_batch(train, rng, config.batch, device))
        if step % LOG_EVERY == 0 or step == steps - 1:
            seconds = round(time.time() - began, 1)
            record = {"step": step, "bpc": loss.item() / BITS, "lr": rate, "sec": seconds}
            log.write(json.dumps(record) + "\n")
            log.flush()
            LOG.info("%s %s", config.name, record)
        if step + 1 in curve_steps and not config.max_steps:
            bits = score(model, validation, device, DEV_B_START, curve_stop).bits_per_byte
            done = (step + 1) * config.batch * CONTEXT
            curve.append({"step": step + 1, "bytes": done, "devB_slice_bpc": bits})
    return curve


def validation_result(config: TrainingConfig, model: PlainTransformer) -> dict[str, float]:
    """Score validation and, unless told not to, save the per-byte scores."""
    if config.max_steps:
        return {}
    validation = load_split("val")
    if config.no_dump:
        bits = score(model, validation, pick_device(), 0, DEV_B_START).bits_per_byte
        return {"devA_bpc": bits}
    scores = score(model, validation, pick_device(), 0, len(validation) - 1)
    path = RUNS / config.name / "dump.npz"
    np.savez_compressed(path, cost=scores.cost, ent=scores.entropy)
    return {
        "val_bpc": scores.bits_per_byte,
        "devA_bpc": float(np.nanmean(scores.cost[:DEV_B_START])),
        "devB_bpc": float(np.nanmean(scores.cost[DEV_B_START:])),
    }


def train(config: TrainingConfig) -> dict[str, Any]:
    """Train one model from scratch and write runs/<name>/."""
    folder = RUNS / config.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    model = PlainTransformer(config.layers, CONTEXT).to(pick_device())
    meta = asdict(config)
    meta.update(steps=config.steps(), device=pick_device(), params=model.parameter_count())
    meta["flops_per_byte"] = flops_per_byte(config.layers, CONTEXT)
    began = time.time()
    with (folder / "log.jsonl").open("w") as log:
        log.write(json.dumps({"meta": meta}) + "\n")
        curve = run_steps(config, model, log)
    result: dict[str, Any] = {"meta": meta, "train_sec": time.time() - began, "curve": curve}
    torch.save(model.state_dict(), folder / "model.pt")
    result.update(validation_result(config, model))
    result["total_sec"] = time.time() - began
    write_json(folder / "result.json", result)
    return result
