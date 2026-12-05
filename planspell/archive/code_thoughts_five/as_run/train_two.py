"""Train version 2: habits, then thoughts with everything else frozen, then all together.

Phases: habit to step 3,000; frozen to 4,500 (only the thoughts learn); together to 8,000. Frozen
means attention and intuition do not change, so the thoughts must find their own use. Same length,
seed, texts, rates and one loss as version 1.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import torch
from torch.nn import functional

from planspell.dataset import load_split
from planspell.four_blocks import LOG2
from planspell.paths import RUNS
from planspell.thought_blocks import Knobs, ThoughtBlocks, detached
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
PHASES = ((3000, "habit"), (4500, "frozen"), (TOTAL, "together"))  # each lasts until this step
EXPLORE = {"frozen": 0.25, "together": 0.15}
THOUGHT_PARTS = ("rivals", "quiet", "voice", "ask")


def phase_at(step: int, phases: tuple[tuple[int, str], ...] = PHASES) -> str:
    """Return what is being learned at this step."""
    return next(kind for end, kind in phases if step < end)


def thinking_steps(step: int, phases: tuple[tuple[int, str], ...] = PHASES) -> int:
    """Return how many steps before this one read the streams."""
    return sum(phase_at(s, phases) != "habit" for s in range(step))


def set_learning(model: ThoughtBlocks, phase: str, parts: tuple[str, ...]) -> None:
    """Let only the named parts learn when the phase is frozen."""
    for name, weight in model.named_parameters():
        weight.requires_grad_(phase != "frozen" or name.split(".")[0] in parts)


def think_loss(
    model: ThoughtBlocksTwo, streams: Streams, piece: torch.Tensor, explore: float
) -> torch.Tensor:
    """Return the cost of the answers of one span, in nats, and carry the minds on."""
    state, steps = model.run(piece[:, :-1], streams.state, Knobs(explore=explore))
    streams.state = detached(state)
    said = torch.stack([step.answer for step in steps], 1)
    return functional.nll_loss(said.flatten(0, 1), piece[:, 1:].flatten())


class Recipe(NamedTuple):
    """What differs between the versions trained this way."""

    name: str
    think: Callable[[Any, Streams, torch.Tensor, float], torch.Tensor]
    parts: tuple[str, ...]  # what learns in the frozen phase
    scores: Callable[[Any, torch.Tensor], dict[str, float]]
    phases: tuple[tuple[int, str], ...] = PHASES
    habit: Callable[[Any, np.ndarray, np.random.Generator], torch.Tensor] | None = None


TWO = Recipe(NAME, think_loss, THOUGHT_PARTS, score)


def one_step(
    model: ThoughtBlocks, recipe: Recipe, step: int, rng: np.random.Generator,
    streams: Streams,
) -> torch.Tensor:
    """Return the loss of one training step."""
    phase = phase_at(step, recipe.phases)
    set_learning(model, phase, recipe.parts)
    if phase == "habit" and recipe.habit is not None:
        return recipe.habit(model, streams.text, rng)
    if phase == "habit":
        starts = rng.integers(0, len(streams.text) - 33, size=BATCH * 2)
        return habit_loss(model, blocks(streams.text, starts, 33))
    return recipe.think(model, streams, streams.following(), EXPLORE[phase])


def main() -> None:
    """Train version 2."""
    train(lambda: ThoughtBlocksTwo(ThoughtConfigTwo()), TWO)


def train(build: Callable[[], ThoughtBlocks], recipe: Recipe) -> None:
    """Build the model after seeding, train it, or continue, and save."""
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    model, rng = build(), np.random.default_rng(0)
    text = load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    folder, began, dev = RUNS / recipe.name, time.time(), dev_texts()
    folder.mkdir(parents=True, exist_ok=True)
    start, streams = restore(folder, model, optimizer, rng), Streams(text, SEED)
    total, streams.reads = recipe.phases[-1][0], thinking_steps(start, recipe.phases)
    streams.places = streams.places + SPAN * streams.reads
    with (folder / "log.jsonl").open("a") as log:
        for step in range(start, total):
            optimizer.param_groups[0]["lr"] = rate_at(step, total)
            phase = phase_at(step, recipe.phases)
            loss = one_step(model, recipe, step, rng, streams)
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("the loss stopped being a number")
            optimizer.zero_grad()
            loss.backward()
            size = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optimizer.step()
            done, notes = step + 1, {"train_bits": float(loss.detach()) / LOG2, "gradient": size}
            if done % SCORE_EVERY == 0:
                notes.update(recipe.scores(model, dev))
                rest = {"optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state}
                save(folder, done, model, rest)
                print(done, phase, {k: round(v, 3) for k, v in notes.items()}, flush=True)
            if done % LOG_EVERY == 0 or done % SCORE_EVERY == 0:
                record = {"step": done, "phase": phase, **notes}
                log.write(json.dumps({**record, "sec": round(time.time() - began, 1)}) + "\n")
                log.flush()
    torch.save(model.state_dict(), folder / "model.pt")
