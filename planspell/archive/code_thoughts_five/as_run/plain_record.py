"""The fair opponent for version 5: a plain 4-layer transformer that sees the same record.

Same 24,000 steps, seed, rate schedule and training text as version 5. Windows of 192 letters, 11
a step: about the 2,048 letters version 5 is graded on per step after its habits. Scored as
version 5 reads: in chunks of 64 letters, each seeing up to 192 letters, itself included.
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
from planspell.plain_model import PlainTransformer
from sessions.four_blocks.long_runs import restore, save
from sessions.four_blocks.small_run import PLAIN_LAYERS, RATE, THREADS
from sessions.thoughts.train_thoughts import (
    LOG_EVERY,
    SCORE_EVERY,
    SEED,
    blocks,
    dev_texts,
    rate_at,
)

NAME, STEPS, WINDOWS = "L_plain_192", 24000, 11
CONTEXT, CHUNK = 192, 64


@torch.no_grad()
def chunked_bits(model: PlainTransformer, text: torch.Tensor) -> torch.Tensor:
    """Return the bits of every guess (texts, places), each seeing at most CONTEXT letters."""
    goal, parts = text[:, 1:], []
    for start in range(0, goal.shape[1], CHUNK):
        end = min(start + CHUNK, goal.shape[1])
        begin = max(0, end - CONTEXT)
        logits = model(text[:, begin:end])[:, start - begin :]
        cost = functional.cross_entropy(
            logits.transpose(1, 2), goal[:, start:end], reduction="none"
        )
        parts.append(cost / LOG2)
    return torch.cat(parts, 1)


def load_plain() -> PlainTransformer:
    """Load the trained opponent."""
    model = PlainTransformer(PLAIN_LAYERS, CONTEXT)
    model.load_state_dict(torch.load(RUNS / NAME / "model.pt", map_location="cpu"))
    return model.eval()


def main() -> None:
    """Train the opponent, or continue, and save."""
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    model, rng = PlainTransformer(PLAIN_LAYERS, CONTEXT), np.random.default_rng(0)
    text = load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    folder, began, dev = RUNS / NAME, time.time(), dev_texts()
    folder.mkdir(parents=True, exist_ok=True)
    start = restore(folder, model, optimizer, rng)
    with (folder / "log.jsonl").open("a") as log:
        for step in range(start, STEPS):
            optimizer.param_groups[0]["lr"] = rate_at(step, STEPS)
            starts = rng.integers(0, len(text) - CONTEXT - 1, size=WINDOWS)
            piece = blocks(text, starts, CONTEXT + 1)
            loss = functional.cross_entropy(model(piece[:, :-1]).transpose(1, 2), piece[:, 1:])
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("the loss stopped being a number")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            done, notes = step + 1, {"train_bits": float(loss.detach()) / LOG2}
            if done % SCORE_EVERY == 0:
                model.eval()
                notes["dev_bits"] = float(chunked_bits(model, dev).mean())
                model.train()
                rest = {"optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state}
                save(folder, done, model, rest)
            if done % LOG_EVERY == 0 or done % SCORE_EVERY == 0:
                record = {"step": done, **notes, "sec": round(time.time() - began, 1)}
                log.write(json.dumps(record) + "\n")
                log.flush()
    torch.save(model.state_dict(), folder / "model.pt")
