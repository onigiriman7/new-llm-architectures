"""Version 4 on long texts: does the memory keep helping as it runs on?

The first run of version 4 was fine for about 100 letters after a fresh memory, then got worse and
worse (about 1 bit lost per letter by 1,000 letters). This reads 64 dev-A texts of 4,096 letters
(from byte 1,000,000 on), with the memory carried all the way, and with a fresh memory every 1,024
letters (as the long run was trained), for each trained version 4. Against intuition alone.
Exploratory: no limits. Writes results/long_text.json.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from planspell.paths import RUNS
from planspell.thought_blocks import Knobs
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import RESULTS
from sessions.thoughts.behaviours_four import load_four, watch
from sessions.thoughts.probes import dev_pieces
from sessions.thoughts.train_four import BIG_NAME, NAME

COUNT, LENGTH, SEED, PART = 64, 4096, 17, 512
WAYS = {"carried": Knobs(), "fresh_every_1024": Knobs(forget_every=1024)}


def by_part(values: torch.Tensor) -> list[float]:
    """Return the mean of every stretch of PART letters."""
    return [round(float(values[:, i : i + PART].mean()), 4) for i in range(0, LENGTH, PART)]


def main() -> None:
    """Read the long texts with every trained version 4, both ways, and save it."""
    torch.set_num_threads(THREADS)
    text, report = dev_pieces(COUNT, LENGTH + 1, SEED), {}
    for run in (NAME, BIG_NAME):
        if not (RUNS / run / "model.pt").exists():
            continue
        model, found = load_four(run), {}
        for way, knobs in WAYS.items():
            seen = watch(model, text, knobs)
            found[way] = {
                "bits": float(seen.bits.mean()),
                "bits_by_512": by_part(seen.bits),
                "saved_by_512": by_part(seen.alone - seen.bits),
                "looks": float(seen.looks.mean()),
            }
            found["intuition_alone_bits"] = float(seen.alone.mean())
            print(run, way, json.dumps(found[way]), flush=True)
        report[run] = found
    result: dict[str, Any] = {"texts": COUNT, "letters_each": LENGTH, **report}
    (RESULTS / "long_text.json").write_text(json.dumps(result, indent=1))
