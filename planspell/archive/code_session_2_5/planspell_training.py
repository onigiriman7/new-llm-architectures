"""Train PlanSpell in four phases, with a detailed log of what happens inside it."""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, TextIO

import numpy as np
import torch

from planspell.awareness import Policy
from planspell.dataset import CONTEXT, load_split
from planspell.model_config import ModelConfig
from planspell.paths import RUNS
from planspell.plain_model import BYTE_VALUES
from planspell.planspell_losses import LossWeights, total_loss
from planspell.planspell_model import PlanSpell
from planspell.planspell_notes import action_notes, gradient_notes, plan_notes, warnings
from planspell.run_files import write_json
from planspell.training import (
    TrainingConfig,
    learning_rate,
    make_optimizer,
    pick_device,
    sample_batch,
)

LOG = logging.getLogger(__name__)
LOG_EVERY = 20
PRICE_SPEED = 0.05
PRICE_LIMITS = (1e-3, 5.0)
START_PRICE = 0.05
UNIGRAM_BYTES = 5_000_000
MAX_GRADIENT = 1.0


@dataclass(frozen=True)
class PlanSpellConfig:
    """Everything that defines one PlanSpell run."""

    name: str
    seed: int
    model: ModelConfig = field(default_factory=ModelConfig)
    weights: LossWeights = field(default_factory=LossWeights)
    lr: float = 2e-3
    bytes: int = 20_000_000
    batch: int = 16
    max_steps: int = 0
    budget: float = 5.0  # average units per byte, overheads included
    phases: tuple[float, float, float, float] = (0.25, 0.15, 0.35, 0.25)
    exploration: float = 0.1

    def steps(self) -> int:
        """Return the number of optimiser steps."""
        return self.max_steps or self.bytes // (self.batch * CONTEXT)


def phase_of(config: PlanSpellConfig, step: int) -> int:
    """Return which phase a step is in: 0 read, 1 shadow, 2 reason, 3 choose."""
    edges = np.cumsum(config.phases) * config.steps()
    return int(min(np.searchsorted(edges, step, side="right"), 3))


def policy_for(phase: int, price: float, exploration: float) -> Policy:
    """Return how choices are made in a phase."""
    if phase == 0:
        return Policy((0.5, 0.5, 0.0))
    if phase == 1:
        return Policy((0.75, 0.25, 0.0))
    if phase == 2:
        return Policy((0.4, 0.3, 0.3))
    return Policy((0.5, 0.25, 0.25), True, price, exploration)


def unigram_log_probs(device: str) -> torch.Tensor:
    """Return the log probability of every byte by itself, from the training text."""
    start = np.asarray(load_split("train")[:UNIGRAM_BYTES])
    smoothed = (np.bincount(start, minlength=BYTE_VALUES) + 1) / (len(start) + BYTE_VALUES)
    return torch.tensor(np.log(smoothed), dtype=torch.float32, device=device)


def next_price(price: float, units: float, budget: float) -> float:
    """Raise the price when too much compute is spent, and lower it when too little is."""
    moved = price * math.exp(PRICE_SPEED * (units - budget))
    return min(max(moved, PRICE_LIMITS[0]), PRICE_LIMITS[1])


class Trainer:
    """One run: model, optimiser, and the price of compute."""

    def __init__(self, config: PlanSpellConfig) -> None:
        """Create the model from its seed."""
        self.config, self.device = config, pick_device()
        torch.manual_seed(config.seed)
        self.model = PlanSpell(config.model).to(self.device)
        self.model.unigram = unigram_log_probs(self.device)
        self.optimizer = make_optimizer(self.model, config.lr)
        self.price = START_PRICE
        shared = {"bytes": config.bytes, "batch": config.batch, "max_steps": config.max_steps}
        self.schedule = TrainingConfig(config.name, 0, config.seed, config.lr, **shared)

    def step(self, step: int, text: torch.Tensor, detailed: bool) -> dict[str, float]:
        """Take one optimiser step and return what was measured."""
        phase = phase_of(self.config, step)
        policy = policy_for(phase, self.price, self.config.exploration)
        output = self.model(text, policy)
        weights = replace(self.config.weights, detailed=detailed)
        parts = total_loss(self.model, output, text, weights, phase)
        self.optimizer.zero_grad(set_to_none=True)
        parts.total.backward()
        parts.notes["gradient_total"] = float(
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRADIENT)
        )
        notes = parts.notes
        if detailed or phase == 3:
            notes.update(action_notes(output, self.config.model))
        if phase == 3:
            self.price = next_price(self.price, notes["units_per_byte"], self.config.budget)
        if detailed:
            notes.update(plan_notes(output))
            notes.update(gradient_notes(self.model))
        self.optimizer.step()
        notes["phase"], notes["price"] = float(phase), self.price
        return notes

    def run(self, log: TextIO) -> list[str]:
        """Run every step, write the log, and return the warnings."""
        rng = np.random.default_rng(self.config.seed)
        train = load_split("train")
        steps, began, found = self.config.steps(), time.time(), []
        for step in range(steps):
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate(self.schedule, step)
            text, _ = sample_batch(train, rng, self.config.batch, self.device)
            detailed = step % LOG_EVERY == 0 or step == steps - 1
            notes = self.step(step, text, detailed)
            if not math.isfinite(notes["final_bits"]):
                raise FloatingPointError(f"the loss stopped being a number at step {step}")
            if not detailed:
                continue
            odd = warnings(notes, int(notes["phase"]))
            found += [f"step {step}: {item}" for item in odd]
            record = {"step": step, "sec": round(time.time() - began, 1), **notes, "warnings": odd}
            log.write(json.dumps(record) + "\n")
            log.flush()
            bits = notes["final_bits"]
            LOG.info("%s step %d %.3f bits %s", self.config.name, step, bits, odd or "")
        return found


def train_planspell(config: PlanSpellConfig) -> dict[str, Any]:
    """Train one PlanSpell model and write runs/<name>/."""
    folder = RUNS / config.name
    folder.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(config)
    meta: dict[str, Any] = asdict(config)
    meta.update(steps=config.steps(), params=trainer.model.parameter_count(), device=trainer.device)
    began = time.time()
    with (folder / "log.jsonl").open("w") as log:
        log.write(json.dumps({"meta": meta}) + "\n")
        found = trainer.run(log)
    torch.save(trainer.model.state_dict(), folder / "model.pt")
    result = {"meta": meta, "train_sec": time.time() - began}
    result.update(price=trainer.price, warnings=found)
    write_json(folder / "result.json", result)
    return result
