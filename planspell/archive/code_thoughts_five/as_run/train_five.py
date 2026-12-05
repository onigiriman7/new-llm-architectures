"""Train version 5 (the second design of the feeling): look back only when surprised.

Phases as version 4's long run: habits to step 3,000; to 6,000 only the memory side learns; then
everything, to 24,000. Habits read windows as long as the record (192 letters). After the habits,
32 texts are read on and on, 64 letters a step. The memory is carried without gradients and starts
fresh every 1,024 letters (two streams at a time); the record (attention's last 192 letters) is
always carried.
The line of surprise is 0 while only the memory learns, so every letter looks (as when learning to
read). From step 6,000 it rises evenly to 3 bits at step 15,000, and stays there.
Loss: the mean bits of every guess: the feeling, the answer, and the letters spelled ahead from
memory alone (4 letters from every 8th letter, counted only while they stay in the same word).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional

from planspell.four_blocks import LOG2
from planspell.thought_blocks import detached, keep
from planspell.thought_blocks_five import Reading, StepFive, ThoughtBlocksFive, ThoughtConfigFive
from sessions.thoughts.plan_probe import spot_in_word
from sessions.thoughts.train_thoughts import Streams, blocks, habit_loss
from sessions.thoughts.train_two import THOUGHT_PARTS, Recipe, train

NAME = "T_thoughts_five"
PHASES = ((3000, "habit"), (6000, "frozen"), (24000, "together"))  # each lasts until this step
RAMP = (3000, 12000)  # spans read: the line rises from 0 to its full height between these
AHEAD_EVERY, RESET_EVERY, HABIT_BATCH = 8, 16, 11
CONFIG = ThoughtConfigFive()
PARTS = (*THOUGHT_PARTS, "news")  # what learns while only the memory side learns


def line_at(reads: int) -> float:
    """Return the line of surprise after this many spans."""
    begin, end = RAMP
    return min(max((reads - begin) / (end - begin), 0.0), 1.0) * CONFIG.surprise_line


def nats(said: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Return the cost in nats of each guess."""
    return -said.gather(-1, goal[..., None])[..., 0]


def ahead_costs(
    step: StepFive, place: int, goal: torch.Tensor, spot: torch.Tensor
) -> list[torch.Tensor]:
    """Return the costs of the letters spelled ahead from one place, while in the same word."""
    found: list[torch.Tensor] = []
    if step.ahead is None:
        return found
    for extra in range(1, len(step.ahead) + 1):
        if place + extra >= goal.shape[1]:
            break
        same = (spot[:, place] >= 0) & (spot[:, place + extra] == spot[:, place] + extra)
        found.append(nats(step.ahead[extra - 1], goal[:, place + extra])[same])
    return found


def guess_costs(steps: list[StepFive], goal: torch.Tensor) -> torch.Tensor:
    """Return the cost in nats of every guess: feelings, answers, and letters spelled ahead."""
    feeling = torch.stack([step.feeling for step in steps], 1)
    answer = torch.stack([step.answer for step in steps], 1)
    parts = [nats(feeling, goal).flatten(), nats(answer, goal).flatten()]
    spot = spot_in_word(goal)
    for place, step in enumerate(steps):
        parts.extend(ahead_costs(step, place, goal, spot))
    return torch.cat(parts)


def think_loss(
    model: ThoughtBlocksFive, streams: Streams, piece: torch.Tensor, explore: float
) -> torch.Tensor:
    """Return the loss of one span, in nats; carry the memory and the record on."""
    del explore
    if streams.state is not None:
        fresh = (torch.arange(len(piece)) + streams.reads - 1) % RESET_EVERY == 0
        streams.state = keep(fresh, model.begin(len(piece)), streams.state)
    reading = Reading(line=line_at(streams.reads), ahead_every=AHEAD_EVERY)
    state, steps, streams.record = model.run(piece[:, :-1], streams.state, reading, streams.record)
    streams.state = detached(state)
    return guess_costs(steps, piece[:, 1:]).mean()


def long_habits(
    model: ThoughtBlocksFive, text: np.ndarray, rng: np.random.Generator
) -> torch.Tensor:
    """Return the cost of intuition alone on windows as long as the record."""
    starts = rng.integers(0, len(text) - CONFIG.context - 1, size=HABIT_BATCH)
    return habit_loss(model, blocks(text, starts, CONFIG.context + 1))


def bits_of(steps: list[StepFive], goal: torch.Tensor, field: str) -> float:
    """Return the mean bits of one kind of guess."""
    said = torch.stack([getattr(step, field) for step in steps], 1)
    return float(nats(said, goal).mean()) / LOG2


@torch.no_grad()
def scores(model: ThoughtBlocksFive, dev: torch.Tensor) -> dict[str, float]:
    """Return dev-A bits written, felt, if every letter looked, by intuition alone; and looks."""
    goal, half = dev[:, 1:], (dev.shape[1] - 1) // 2
    steps = model.run(dev[:, :-1])[1]
    always = model.run(dev[:, :-1], None, Reading(line=0.0))[1]
    alone = torch.cat([model.habits(dev[:, i : i + half]) for i in (0, half)], 1)
    return {
        "dev_bits": bits_of(steps, goal, "answer"),
        "dev_feeling_bits": bits_of(steps, goal, "feeling"),
        "dev_look_share": float(torch.stack([step.looked for step in steps]).float().mean()),
        "dev_always_look_bits": bits_of(always, goal, "answer"),
        "dev_habit_bits": float(functional.nll_loss(alone.flatten(0, 1), goal.flatten())) / LOG2,
    }


FIVE = Recipe(NAME, think_loss, PARTS, scores, PHASES, long_habits)


def main() -> None:
    """Train version 5."""
    train(lambda: ThoughtBlocksFive(CONFIG), FIVE)
