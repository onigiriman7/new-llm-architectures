"""Train version 2: habits, thoughts with everything else frozen, all together; twice over.

Phases: habit to step 3,000; frozen to 4,500 (only thoughts learn); together to 5,500; habit to
6,000; frozen to 6,750; together to 8,000. Frozen means attention and intuition do not change, so
the thoughts must find their own use. Same length, seed, texts and rates as version 1.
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
from planspell.thought_blocks import Knobs, detached
from planspell.thought_blocks_two import ThoughtBlocksTwo, ThoughtConfigTwo
from sessions.four_blocks.long_runs import restore, save
from sessions.four_blocks.small_run import RATE, THREADS
from sessions.thoughts.train_thoughts import (
    BATCH,
    LOG_EVERY,
    SCORE_EVERY,
    SEED,
    SPAN,
    TOTAL,
    Streams,
    blocks,
    dev_texts,
    habit_loss,
    rate_at,
    score,
)

NAME = "T_thoughts_two"
PHASES = [(3000, "habit"), (4500, "frozen"), (5500, "together"), (6000, "habit")]
PHASES += [(6750, "frozen"), (TOTAL, "together")]  # each entry: the phase lasts until this step
EXPLORE = {"frozen": 0.25, "together": 0.15}
THOUGHT_PARTS = ("rivals", "quiet", "voice", "bind", "ask")


def phase_at(step: int) -> str:
    """Return what is being learned at this step."""
    return next(kind for end, kind in PHASES if step < end)


def thinking_steps(step: int) -> int:
    """Return how many steps before this one read the streams."""
    return sum(phase_at(s) != "habit" for s in range(step))


def set_learning(model: ThoughtBlocksTwo, phase: str) -> None:
    """Let only the thoughts learn when the phase is frozen."""
    for name, weight in model.named_parameters():
        weight.requires_grad_(phase != "frozen" or name.split(".")[0] in THOUGHT_PARTS)


def think_loss(
    model: ThoughtBlocksTwo, streams: Streams, piece: torch.Tensor, explore: float
) -> torch.Tensor:
    """Return the cost of the answers of one span, in nats, and carry the minds on."""
    state, steps = model.run(piece[:, :-1], streams.state, Knobs(explore=explore))
    streams.state = detached(state)
    said = torch.stack([step.answer for step in steps], 1)
    return functional.nll_loss(said.flatten(0, 1), piece[:, 1:].flatten())


def one_step(
    model: ThoughtBlocksTwo, step: int, text: np.ndarray, rng: np.random.Generator,
    streams: Streams,
) -> torch.Tensor:
    """Return the loss of one training step."""
    phase = phase_at(step)
    set_learning(model, phase)
    if phase == "habit":
        starts = rng.integers(0, len(text) - 33, size=BATCH * 2)
        return habit_loss(model, blocks(text, starts, 33))
    return think_loss(model, streams, streams.following(), EXPLORE[phase])


@torch.no_grad()
def notes_of(model: ThoughtBlocksTwo, dev: torch.Tensor) -> dict[str, float]:
    """Return the usual scores, and how often a joint thought is on stage."""
    notes = score(model, dev)
    stage = torch.stack([s.stage for s in model.run(dev[:, :-1])[1]], 1)
    notes["stage_joint"] = float((stage > model.config.thoughts).float().mean())
    return notes


def main() -> None:
    """Train, or continue, and save."""
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    model, rng = ThoughtBlocksTwo(ThoughtConfigTwo()), np.random.default_rng(0)
    text = load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    folder, began, dev = RUNS / NAME, time.time(), dev_texts()
    folder.mkdir(parents=True, exist_ok=True)
    start, streams = restore(folder, model, optimizer, rng), Streams(text, SEED)
    streams.places = streams.places + SPAN * thinking_steps(start)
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
                notes.update(notes_of(model, dev))
                rest = {"optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state}
                save(folder, done, model, rest)
                print(done, phase_at(step), {k: round(v, 3) for k, v in notes.items()}, flush=True)
            if done % LOG_EVERY == 0 or done % SCORE_EVERY == 0:
                record = {"step": done, "phase": phase_at(step), **notes}
                log.write(json.dumps({**record, "sec": round(time.time() - began, 1)}) + "\n")
                log.flush()
    torch.save(model.state_dict(), folder / "model.pt")
