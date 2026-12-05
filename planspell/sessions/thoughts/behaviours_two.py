"""The six behaviours for version 2, with the same limits and code, and three more.

Limits set before training version 2 (and after looking inside version 1):
7. Thoughts matter: the mind saves at least 0.05 bits against nobody ever on stage.
8. Different: at least 3 of the 4 thoughts each hold the stage for at least 5% of the letters, and
   the average spread between the thoughts' bits is at least 1.5 times that of version 1.
9. Lasting help: for at least 2 of the 4 thoughts, its strength (energy less tiredness) correlates
   at least 0.10 with the bits it saves on the next letter. Version 1 had 0.008 to 0.032.
One seed. Version 1 is scored with the same code for the comparison.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from planspell.paths import RUNS
from planspell.run_files import write_json
from planspell.thought_blocks_two import ThoughtBlocksTwo, ThoughtConfigTwo
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import (
    LENGTH,
    RESULTS,
    TEXTS,
    aha,
    boredom,
    come_back,
    flip,
    hold,
    sanity,
    wander,
)
from sessions.thoughts.probes import dev_pieces, load_thoughts, together, watch
from sessions.thoughts.train_two import NAME


def load_two() -> ThoughtBlocksTwo:
    """Load the trained version 2."""
    model = ThoughtBlocksTwo(ThoughtConfigTwo())
    model.load_state_dict(torch.load(RUNS / NAME / "model.pt", map_location="cpu"))
    return model.eval()


def different(report: dict[str, Any], first: float) -> dict[str, Any]:
    """Return whether the four thoughts are used, and differ more than in version 1."""
    used = sum(x >= 0.05 for x in report["stage_share_nobody_first"][1:])
    ratio = report["spread_between_thoughts"] / first
    passed = used >= 3 and ratio >= 1.5
    return {"used_thoughts": used, "spread_against_version_1": ratio, "pass": passed}


def lasting(model: ThoughtBlocksTwo, text: torch.Tensor) -> dict[str, Any]:
    """Return how well each thought's strength foretells the bits it saves next."""
    seen = watch(model, text)
    saving = seen.each_bits[..., :1] - seen.each_bits[..., 1:]
    strength = seen.energy - seen.tired
    each = [together(strength[..., k], saving[..., k]) for k in range(model.config.thoughts)]
    return {"correlation": each, "pass": sum(x >= 0.10 for x in each) >= 2}


def main() -> None:
    """Run every test on version 2, and save it."""
    torch.set_num_threads(THREADS)
    model, text = load_two(), dev_pieces(TEXTS, LENGTH, 11)
    report: dict[str, Any] = {"sanity": sanity(model, text)}
    first = sanity(load_thoughts(), text)["spread_between_thoughts"]
    report["different"] = different(report["sanity"], first)
    saved = report["sanity"]["bits_if_nobody_ever_on_stage"] - report["sanity"]["bits"]
    report["thoughts_matter"] = {"saved": saved, "pass": saved >= 0.05}
    report["lasting_help"] = lasting(model, text)
    report["hold"], report["flip"] = hold(model, text), flip(model, 21)
    report["come_back"], report["aha"] = come_back(model, 31), aha(model, text)
    report["boredom"], report["wander"] = boredom(model, 41), wander(model, text)
    write_json(RESULTS / "behaviours_two.json", report)
    print(json.dumps(report, indent=1))
