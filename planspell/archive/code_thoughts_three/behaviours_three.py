"""Tests of version 3: the six behaviours, with the same limits and code, and three more.

Limits set before training version 3:
7. Thoughts matter: the mind saves at least 0.05 bits against nobody ever on stage.
8. Awareness chooses: its predicted help correlates at least 0.20 with the help that follows; on
   letters with a speaker, the speaker saves at least 0.02 bits more than the average thought would
   have there; and with predictions shuffled between texts, at most half of that advantage is left.
9. Plan: the read-out of plan_probe.py finds that the thoughts add at least 0.05 bits, both 2 and 4
   letters ahead inside the current word, and more there than for a later word; and some thought
   helps at least 0.02 bits more on later letters of a word than on its first letter.
One seed. A pass means the behaviour exists in this model, not that it is useful.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from planspell.paths import RUNS
from planspell.run_files import write_json
from planspell.thought_blocks_three import ThoughtBlocksThree, ThoughtConfigThree
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import (
    LENGTH,
    RESULTS,
    SHUFFLED,
    TEXTS,
    aha,
    boredom,
    come_back,
    flip,
    hold,
    sanity,
    wander,
)
from sessions.thoughts.plan_probe import READ_TEXTS, help_along, read_outs
from sessions.thoughts.plan_probe import SEED as PLAN_SEED
from sessions.thoughts.probes import Record, dev_pieces, mean_at, together, watch
from sessions.thoughts.train_three import NAME


def load_three() -> ThoughtBlocksThree:
    """Load the trained version 3."""
    model = ThoughtBlocksThree(ThoughtConfigThree())
    model.load_state_dict(torch.load(RUNS / NAME / "model.pt", map_location="cpu"))
    return model.eval()


def advantage(record: Record) -> float:
    """Return how much more the speaker saves than the average thought, where someone speaks."""
    saving = record.each_bits[..., :1] - record.each_bits[..., 1:]
    on = record.stage > 0
    speaker = saving.gather(-1, (record.stage - 1).clamp(min=0)[..., None])[..., 0]
    return mean_at(speaker - saving.mean(-1), on)


def chooses(model: ThoughtBlocksThree, text: torch.Tensor) -> dict[str, Any]:
    """Return whether awareness foretells help and gives the stage to the thought that helps."""
    seen, mixed = watch(model, text), watch(model, text, SHUFFLED)
    link = together(seen.energy[:, :-1], seen.dopamine[:, 1:])
    normal, shuffled = advantage(seen), advantage(mixed)
    result = {"correlation": link, "advantage": normal, "advantage_shuffled": shuffled}
    result["pass"] = link >= 0.20 and normal >= 0.02 and shuffled <= normal / 2
    return result


def plan(model: ThoughtBlocksThree) -> dict[str, Any]:
    """Return the plan read-out and the help along the word."""
    text = dev_pieces(READ_TEXTS, LENGTH, PLAN_SEED)
    found = read_outs(model, text)
    along = help_along(model, text[-64:])
    rise = max(row["later"] - row["first"] for name, row in along.items() if name != "on_stage")
    inside = [found[f"ahead_{k}"]["all_thoughts"] for k in (2, 4)]
    held = all(row["inside"] >= 0.05 and row["inside"] > row["later"] for row in inside)
    return {"read_out": found, "help_along": along, "rise": rise, "pass": held and rise >= 0.02}


def main() -> None:
    """Run every test on version 3, and save it."""
    torch.set_num_threads(THREADS)
    model, text = load_three(), dev_pieces(TEXTS, LENGTH, 11)
    report: dict[str, Any] = {"sanity": sanity(model, text)}
    saved = report["sanity"]["bits_if_nobody_ever_on_stage"] - report["sanity"]["bits"]
    report["thoughts_matter"] = {"saved": saved, "pass": saved >= 0.05}
    report["chooses"] = chooses(model, text)
    report["hold"], report["flip"] = hold(model, text), flip(model, 21)
    report["come_back"], report["aha"] = come_back(model, 31), aha(model, text)
    report["boredom"], report["wander"] = boredom(model, 41), wander(model, text)
    report["plan"] = plan(model)
    write_json(RESULTS / "behaviours_three.json", report)
    print(json.dumps(report, indent=1))
