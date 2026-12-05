"""Train version 3: version 2's phases, seed, texts and rates, with three losses.

1. What was said: bits of the letter actually spoken (as before).
2. Look-ahead: every thought, speaking or not, is scored on its guesses of the next 1 to 4 letters,
   weighted 1, 1/2, 1/3, 1/4, all times 0.3.
3. Awareness: squared error of its predicted help against the help each thought really gave on
   the next letter. Only awareness learns from it.
The logged train_bits are the sum of the three, in bits. In the frozen phase only the thoughts, the
marks for letters ahead and awareness learn.
"""

from __future__ import annotations

import torch
from torch.nn import functional

from planspell.four_blocks import LOG2
from planspell.thought_blocks import Knobs, detached
from planspell.thought_blocks_three import ThoughtBlocksThree, ThoughtConfigThree
from sessions.thoughts.train_thoughts import Streams, score
from sessions.thoughts.train_two import THOUGHT_PARTS, Recipe, train

NAME = "T_thoughts_three"
AHEAD_WEIGHT = 0.3
PARTS = (*THOUGHT_PARTS, "marker", "judge")


def ahead_bits(steps: list, piece: torch.Tensor) -> list[torch.Tensor]:
    """Return, for 1 to 4 letters ahead, every thought's cost per place, in nats."""
    guesses, costs = torch.stack([step.ahead for step in steps], 1), []
    for distance in range(1, guesses.shape[3] + 1):
        count = min(guesses.shape[1], piece.shape[1] - distance)
        goal = piece[:, distance : distance + count, None].expand(-1, -1, guesses.shape[2])
        said = guesses[:, :count, :, distance - 1]
        costs.append(-said.gather(-1, goal[..., None])[..., 0])
    return costs


def judge_error(steps: list) -> torch.Tensor:
    """Return awareness's squared error, in bits squared."""
    guess = torch.stack([step.energy for step in steps], 1)[:, :-1]
    real = torch.stack([step.dopamine for step in steps], 1)[:, 1:]
    return functional.mse_loss(guess, real)


def think_loss(
    model: ThoughtBlocksThree, streams: Streams, piece: torch.Tensor, explore: float
) -> torch.Tensor:
    """Return the three losses of one span, in nats, and carry the minds on."""
    state, steps = model.run(piece[:, :-1], streams.state, Knobs(explore=explore))
    streams.state = detached(state)
    said = torch.stack([step.answer for step in steps], 1)
    spoken = functional.nll_loss(said.flatten(0, 1), piece[:, 1:].flatten())
    costs = ahead_bits(steps, piece)
    ahead = sum(cost.mean() / distance for distance, cost in enumerate(costs, start=1))
    return spoken + AHEAD_WEIGHT * ahead + judge_error(steps)


@torch.no_grad()
def scores(model: ThoughtBlocksThree, dev: torch.Tensor) -> dict[str, float]:
    """Return the usual scores, look-ahead bits, and how well awareness predicts help."""
    notes = score(model, dev)
    steps = model.run(dev[:, :-1])[1]
    for distance, cost in enumerate(ahead_bits(steps, dev), start=1):
        notes[f"ahead_{distance}_bits"] = float(cost.mean()) / LOG2
    guess = torch.stack([step.energy for step in steps], 1)[:, :-1].flatten()
    real = torch.stack([step.dopamine for step in steps], 1)[:, 1:].flatten()
    notes["judge_error"] = float(judge_error(steps))
    notes["judge_correlation"] = float(torch.corrcoef(torch.stack([guess, real]))[0, 1])
    return notes


THREE = Recipe(NAME, think_loss, PARTS, scores)


def main() -> None:
    """Train version 3."""
    train(lambda: ThoughtBlocksThree(ThoughtConfigThree()), THREE)
