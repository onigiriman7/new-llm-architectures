"""Train the competing-thoughts model: habits first, then everything, on long carried-on streams.

Phase 1 (3,000 steps): intuition alone on random 32-letter blocks. Phase 2 (5,000 steps): 32 texts
are read on and on, 64 letters a step, and the mind is carried from step to step without its
gradients. A quarter of the letters get a random stage, so that every thought is tried and
intuition alone stays trained. One loss: bits of the most confident tick. Seed 0.
A stopped run continues from its checkpoint with fresh minds.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
from torch.nn import functional

from planspell.dataset import load_split
from planspell.four_blocks import LOG2
from planspell.paths import RUNS
from planspell.thought_blocks import Knobs, State, ThoughtBlocks, ThoughtConfig, detached
from sessions.four_blocks.long_runs import restore, save
from sessions.four_blocks.small_run import RATE, THREADS, WARMUP

NAME, SEED = "T_thoughts", 0
HABIT_STEPS, THINK_STEPS, BATCH, SPAN = 3000, 5000, 32, 64
EXPLORE, LOG_EVERY, SCORE_EVERY = 0.25, 25, 250
TOTAL = HABIT_STEPS + THINK_STEPS


def rate_at(step: int, total: int = TOTAL) -> float:
    """Warm up, then follow a cosine down to a tenth over the whole run."""
    if step < WARMUP:
        return RATE * (step + 1) / WARMUP
    return RATE * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - WARMUP) / (total - WARMUP))))


def blocks(text: np.ndarray, starts: np.ndarray, length: int) -> torch.Tensor:
    """Return pieces of text as letters."""
    rows = np.stack([np.asarray(text[i : i + length]) for i in starts])
    return torch.from_numpy(rows.astype(np.int64))


class Streams:
    """Texts that are read on and on, with the minds that read them."""

    def __init__(self, text: np.ndarray, seed: int) -> None:
        """Choose where every text starts."""
        self.text = text
        self.places = np.random.default_rng(seed).integers(0, len(text) // 2, size=BATCH)
        self.state: State | None = None
        self.reads = 0  # spans read so far
        self.record: torch.Tensor | None = None  # what attention can still see (version 5)

    def following(self) -> torch.Tensor:
        """Return the next letters of every text, and one more to guess."""
        piece = blocks(self.text, self.places, SPAN + 1)
        self.places = self.places + SPAN
        self.reads += 1
        return piece


def habit_loss(model: ThoughtBlocks, piece: torch.Tensor) -> torch.Tensor:
    """Return the cost of intuition alone, in nats."""
    said = model.habits(piece[:, :-1])
    return functional.nll_loss(said.flatten(0, 1), piece[:, 1:].flatten())


def think_loss(model: ThoughtBlocks, streams: Streams, piece: torch.Tensor) -> torch.Tensor:
    """Return the cost of the answers of one span, in nats, and carry the minds on."""
    state, steps = model.run(piece[:, :-1], streams.state, Knobs(explore=EXPLORE))
    streams.state = detached(state)
    said = torch.stack([step.answer for step in steps], 1)
    return functional.nll_loss(said.flatten(0, 1), piece[:, 1:].flatten())


@torch.no_grad()
def score(model: ThoughtBlocks, dev: torch.Tensor) -> dict[str, float]:
    """Return dev-A bits with the mind, and with intuition alone."""
    steps = model.run(dev[:, :-1])[1]
    said = torch.stack([step.answer for step in steps], 1)
    goal = dev[:, 1:]
    alone = torch.cat([model.habits(dev[:, i : i + 32]) for i in range(0, dev.shape[1] - 1, 32)], 1)
    stage = torch.stack([step.stage for step in steps], 1)
    result = {
        "dev_bits": float(functional.nll_loss(said.flatten(0, 1), goal.flatten())) / LOG2,
        "dev_habit_bits": float(functional.nll_loss(alone.flatten(0, 1), goal.flatten())) / LOG2,
        "dev_ticks": float(torch.stack([s.ran.sum(0) for s in steps], 1).float().mean()),
    }
    for number in range(1 + model.config.thoughts):
        result[f"stage_{number}"] = float((stage == number).float().mean())
    return result


def one_step(
    model: ThoughtBlocks, step: int, text: np.ndarray, rng: np.random.Generator, streams: Streams
) -> torch.Tensor:
    """Return the loss of one training step."""
    if step < HABIT_STEPS:
        starts = rng.integers(0, len(text) - 33, size=BATCH * 2)
        return habit_loss(model, blocks(text, starts, 33))
    return think_loss(model, streams, streams.following())


def dev_texts() -> torch.Tensor:
    """Return the dev-A texts used for every score: 32 of 256 letters, and one more."""
    return blocks(load_split("val"), np.arange(32) * 257, 257)


def main() -> None:
    """Train, or continue, and save."""
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    model, text, rng = ThoughtBlocks(ThoughtConfig()), load_split("train"), np.random.default_rng(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    folder, began, dev = RUNS / NAME, time.time(), dev_texts()
    folder.mkdir(parents=True, exist_ok=True)
    start, streams = restore(folder, model, optimizer, rng), Streams(text, SEED)
    streams.places = streams.places + SPAN * max(0, start - HABIT_STEPS)
    with (folder / "log.jsonl").open("a") as log:
        for step in range(start, TOTAL):
            optimizer.param_groups[0]["lr"] = rate_at(step)
            loss = one_step(model, step, text, rng, streams)
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("the loss stopped being a number")
            optimizer.zero_grad()
            loss.backward()
            size = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optimizer.step()
            done, notes = step + 1, {"train_bits": float(loss.detach()) / LOG2, "gradient": size}
            if done % SCORE_EVERY == 0:
                notes.update(score(model, dev))
                rest = {"optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state}
                save(folder, done, model, rest)
                print(done, {k: round(v, 3) for k, v in notes.items()}, flush=True)
            if done % LOG_EVERY == 0 or done % SCORE_EVERY == 0:
                record = {"step": done, "sec": round(time.time() - began, 1), **notes}
                log.write(json.dumps(record) + "\n")
                log.flush()
    torch.save(model.state_dict(), folder / "model.pt")
