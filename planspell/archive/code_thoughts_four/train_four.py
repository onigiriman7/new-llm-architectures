"""Train version 4: version 2's phases, seed, texts and rates, with one loss for every guess.

Loss = the mean over ticks (the feeling, then each look) of
    bits of the guess standing after that tick + 0.1 x how unsure it is (1 - confidence).
A text that stopped looking keeps its guess, so stopping early on a wrong guess costs every tick
after it. Being unsure costs a little on every tick, because a tick only runs while unsure: this is
the price of thinking. No other loss. In the frozen phase only the memory, its quieting, its voice
and what it asks attention learn.
"""

from __future__ import annotations

import torch
from torch.nn import functional

from planspell.four_blocks import LOG2
from planspell.thought_blocks import detached
from planspell.thought_blocks_four import StepFour, ThoughtBlocksFour, ThoughtConfigFour
from sessions.thoughts.train_thoughts import Streams
from sessions.thoughts.train_two import THOUGHT_PARTS, Recipe, train

NAME = "T_thoughts_four"


def tick_costs(steps: list[StepFour], goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return, for every tick, the cost of the standing guess in nats, and the unsureness."""
    guesses = torch.stack([step.guesses for step in steps], 2)  # ticks, batch, time, 256
    place = goal[None, ..., None].expand(len(guesses), -1, -1, 1)
    cost = -guesses.gather(-1, place)[..., 0]
    unsure = 1 - torch.stack([step.sure for step in steps], 2)
    return cost, unsure


def think_loss(
    model: ThoughtBlocksFour, streams: Streams, piece: torch.Tensor, explore: float
) -> torch.Tensor:
    """Return the loss of one span, in nats, and carry the minds on (explore is not used)."""
    del explore
    state, steps = model.run(piece[:, :-1], streams.state)
    streams.state = detached(state)
    cost, unsure = tick_costs(steps, piece[:, 1:])
    return cost.mean() + model.config.unsure_cost * unsure.mean()


@torch.no_grad()
def scores(model: ThoughtBlocksFour, dev: torch.Tensor) -> dict[str, float]:
    """Return dev-A bits of the answer, of the feeling, of intuition alone, and looks used."""
    steps = model.run(dev[:, :-1])[1]
    cost, unsure = tick_costs(steps, dev[:, 1:])
    alone = torch.cat([model.habits(dev[:, i : i + 32]) for i in range(0, dev.shape[1] - 1, 32)], 1)
    habit = functional.nll_loss(alone.flatten(0, 1), dev[:, 1:].flatten())
    looks = torch.stack([step.ran[1:].sum(0) for step in steps]).float()
    return {
        "dev_bits": float(cost[-1].mean()) / LOG2,
        "dev_habit_bits": float(habit) / LOG2,
        "dev_feeling_bits": float(cost[0].mean()) / LOG2,
        "dev_first_look_bits": float(cost[1].mean()) / LOG2,
        "dev_looks": float(looks.mean()),
        "dev_unsure": float(unsure.mean()),
    }


FOUR = Recipe(NAME, think_loss, THOUGHT_PARTS, scores)


def main() -> None:
    """Train version 4."""
    train(lambda: ThoughtBlocksFour(ThoughtConfigFour()), FOUR)
