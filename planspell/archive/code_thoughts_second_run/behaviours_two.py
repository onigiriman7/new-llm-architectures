"""The six behaviours for version 2, with the same limits, and three more for what version 2 added.

Limits set before training version 2. The first six are those of behaviours.py, except that
"come back" follows the leading single thought among all thoughts. In addition:
7. Thoughts matter: the mind saves at least 0.05 bits against nobody ever on stage.
8. Different: at least 3 of the 4 thoughts each hold the stage for at least 5% of the letters, and
   the average spread between the thoughts' bits is at least 1.5 times that of version 1.
9. Merging: a joint thought is on stage for at least 2% of letters; there it saves at least 0.02
   bits against the better of its two partners (both scored on that same letter, with hindsight
   against it); and cutting its own voice costs at least 0.02 bits on those letters.
One seed. Version 1 is scored with the same code for the comparison. The test of hypothesis 8 and 9
is about this model only.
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
    SHUFFLED,
    SILENT,
    START,
    TEXTS,
    aha,
    boredom,
    flip,
    hold,
    wander,
)
from sessions.thoughts.probes import dev_pieces, load_thoughts, mean_at, watch
from sessions.thoughts.train_two import NAME

END, BACK, LEAD, LATER = 128, 160, 32, 24


def load_two() -> ThoughtBlocksTwo:
    """Load the trained version 2."""
    model = ThoughtBlocksTwo(ThoughtConfigTwo())
    model.load_state_dict(torch.load(RUNS / NAME / "model.pt", map_location="cpu"))
    return model.eval()


def come_back_two(model: ThoughtBlocksTwo, seed: int) -> dict[str, Any]:
    """Return how often the earlier leading thought is back after an interruption."""
    old, between, new = (dev_pieces(TEXTS, LENGTH, seed + k) for k in range(3))
    same, other = old.clone(), old.clone()
    for text in (same, other):
        text[:, END:BACK] = between[:, END:BACK]
    same[:, BACK:] = old[:, END : END + LENGTH - BACK]
    other[:, BACK:] = new[:, END : END + LENGTH - BACK]
    result: dict[str, Any] = {}
    for name, knobs in (("normal", None), ("shuffled", SHUFFLED)):
        rates = []
        for text in (same, other):
            stage = watch(model, text, knobs).stage
            recent, many = stage[:, END - LEAD : END], 1 + model.config.thoughts + model.joints
            counts = torch.stack([(recent == k).sum(1) for k in range(1, many)], 1)
            lead, used = counts.argmax(1) + 1, counts.max(1).values > 0
            later = stage[:, BACK + START : BACK + START + LATER] == lead[:, None]
            rates.append(mean_at(later, used[:, None].expand_as(later)))
        result[name], result[name + "_rates"] = rates[0] - rates[1], rates
    result["pass"] = result["normal"] >= 0.10 and result["shuffled"] <= result["normal"] / 2
    return result


def sanity_two(model: ThoughtBlocksTwo, text: torch.Tensor) -> dict[str, Any]:
    """Return bits, who is on stage, and how different the single thoughts are."""
    seen, silent = watch(model, text), watch(model, text, SILENT)
    places, many = seen.each_bits.shape[2], model.config.thoughts
    share = [float((seen.stage == k).float().mean()) for k in range(places)]
    return {
        "bits": float(seen.bits.mean()),
        "bits_if_nobody_ever_on_stage": float(silent.bits.mean()),
        "stage_share_nobody_first": share,
        "bits_of_each_candidate": [float(x) for x in seen.each_bits.mean((0, 1))],
        "spread_between_thoughts": float(seen.each_bits[..., 1 : 1 + many].std(-1).mean()),
        "bits_hindsight_best": float(seen.each_bits.min(-1).values.mean()),
        "ticks": float(seen.ticks.float().mean()),
        "mean_dopamine": [float(x) for x in seen.dopamine.mean((0, 1))],
    }


def different(report: dict[str, Any], first: torch.Tensor) -> dict[str, Any]:
    """Return whether the four thoughts are used, and differ more than in version 1."""
    share = report["stage_share_nobody_first"][1:5]
    used = sum(x >= 0.05 for x in share)
    ratio = report["spread_between_thoughts"] / float(first)
    passed = used >= 3 and ratio >= 1.5
    return {"used_thoughts": used, "spread_against_version_1": ratio, "pass": passed}


def merging(model: ThoughtBlocksTwo, text: torch.Tensor) -> dict[str, Any]:
    """Return how much a merger is worth over its better partner, and its own voice."""
    many, seen = model.config.thoughts, watch(model, text)
    on = seen.stage > many
    joint = (seen.stage - 1 - many).clamp(min=0)
    partners = [1 + model.rivals.first_of[joint], 1 + model.rivals.second_of[joint]]
    bits = [seen.each_bits.gather(2, p[..., None])[..., 0] for p in partners]
    mine = seen.each_bits.gather(2, seen.stage[..., None])[..., 0]
    saved = mean_at(torch.minimum(*bits) - mine, on)
    model.binding = 0.0
    cut = watch(model, text)
    model.binding = 1.0
    lost = mean_at(cut.each_bits.gather(2, seen.stage[..., None])[..., 0] - mine, on)
    share = float(on.float().mean())
    result = {"share": share, "saved_over_better_partner": saved, "lost_without_its_voice": lost}
    result["pass"] = bool(share >= 0.02 and saved >= 0.02 and lost >= 0.02)
    return result


def main() -> None:
    """Run every test on version 2, and save it."""
    torch.set_num_threads(THREADS)
    model, text = load_two(), dev_pieces(TEXTS, LENGTH, 11)
    old = watch(load_thoughts(), text)
    report: dict[str, Any] = {"sanity": sanity_two(model, text)}
    many = 1 + model.config.thoughts
    report["different"] = different(report["sanity"], old.each_bits[..., 1:many].std(-1).mean())
    saved = report["sanity"]["bits_if_nobody_ever_on_stage"] - report["sanity"]["bits"]
    report["thoughts_matter"] = {"saved": saved, "pass": saved >= 0.05}
    report["merging"] = merging(model, text)
    report["hold"], report["flip"] = hold(model, text), flip(model, 21)
    report["come_back"], report["aha"] = come_back_two(model, 31), aha(model, text)
    report["boredom"], report["wander"] = boredom(model, 41), wander(model, text)
    write_json(RESULTS / "behaviours_two.json", report)
    print(json.dumps(report, indent=1))
