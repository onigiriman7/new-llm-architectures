"""Six behaviours of the competing thoughts, each against the cut that should remove it.

Limits set before training. Each behaviour passes only if every condition listed for it holds.
1. Hold: the mind saves at least 0.05 bits on the first 8 letters of a block against a mind reset
   at each block, and the share of letters in stage stretches over 32 letters is at least 0.10
   above the shuffled-dopamine control.
2. Flip: at a splice to another text, at least 0.10 more texts switch stage within 16 letters than
   at the same place unspliced, and shuffling dopamine leaves at most half of that.
3. Come back: after a 32-letter interruption, the thought that led before it is on stage at least
   0.10 more often if the old text goes on than if a new one starts; shuffled leaves half at most.
4. Aha: where the stage passes to a thought, that thought saves at least 0.10 bits and lowers
   entropy by at least 0.10 against the old one, on the same letter; shuffled leaves half at most.
5. Boredom: a 40-letter line six times over: bits fall to at most 0.8 of the first time, ticks to at
   most 0.9, and a mind reset every 32 letters keeps at most half of the fall in bits.
6. Wandering: in quiet stretches the stage changes at least 0.01 times a letter, cutting tiredness
   removes at least half of that, and the old stage returns within 16 letters at least 0.10 more
   often when a big surprise comes than when none does.
One seed. The reading of a pass: the behaviour exists in this model; not that it is useful.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from planspell.paths import PROJECT
from planspell.run_files import write_json
from planspell.thought_blocks import Knobs, ThoughtBlocks
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.probes import (
    Record,
    dev_pieces,
    load_thoughts,
    mean_at,
    run_lengths,
    spliced,
    switches,
    watch,
)

RESULTS = PROJECT / "sessions" / "thoughts" / "results"
TEXTS, LENGTH, BLOCK = 128, 257, 32
SHUFFLED, NO_TIRING = Knobs(shuffled=True), Knobs(tiring=False)
FORGETFUL, SILENT = Knobs(forget_every=BLOCK), Knobs(feeding=False)
CUT, AFTER, START, LINE, TIMES = 144, 16, 8, 40, 6
QUIET, WINDOW, TOP = 0.25, 16, 0.9


def sanity(model: ThoughtBlocks, text: torch.Tensor) -> dict[str, Any]:
    """Return bits, who is on stage, and how different the thoughts are."""
    seen, silent = watch(model, text), watch(model, text, SILENT)
    share = [float((seen.stage == k).float().mean()) for k in range(1 + model.config.thoughts)]
    spread = seen.each_bits[..., 1:].std(-1)
    return {
        "bits": float(seen.bits.mean()),
        "bits_if_nobody_ever_on_stage": float(silent.bits.mean()),
        "stage_share_nobody_first": share,
        "bits_of_each_candidate": [float(x) for x in seen.each_bits.mean((0, 1))],
        "spread_between_thoughts": float(spread.mean()),
        "bits_hindsight_best": float(seen.each_bits.min(-1).values.mean()),
        "ticks": float(seen.ticks.float().mean()),
        "mean_dopamine": [float(x) for x in seen.dopamine.mean((0, 1))],
    }


def hold(model: ThoughtBlocks, text: torch.Tensor) -> dict[str, Any]:
    """Return whether thoughts last, and whether the carried mind helps at block starts."""
    seen, shuffled = watch(model, text), watch(model, text, SHUFFLED)
    forgot = watch(model, text, FORGETFUL)
    places = torch.arange(seen.bits.shape[1])
    starts = ((places % BLOCK) < START) & (places >= BLOCK)

    def lasting(record: Record) -> float:
        """Return the share of letters in long stretches of one thought."""
        return float(((run_lengths(record.stage) > BLOCK) & (record.stage > 0)).float().mean())

    saved = float((forgot.bits - seen.bits)[:, starts].mean())
    long, mixed = lasting(seen), lasting(shuffled)
    result: dict[str, Any] = {"saved_at_block_starts": saved, "long": long, "long_shuffled": mixed}
    result["pass"] = saved >= 0.05 and long - mixed >= 0.10
    return result


def switched_soon(record: Record, place: int) -> float:
    """Return the share of texts whose stage changes within the window after a place."""
    return float(switches(record.stage)[:, place : place + AFTER].any(1).float().mean())


def flip(model: ThoughtBlocks, seed: int) -> dict[str, Any]:
    """Return how often the stage changes at a splice, compared with no splice."""
    whole, mixed = spliced(LENGTH, CUT, TEXTS, seed)
    extra = {}
    for name, knobs in (("normal", None), ("shuffled", SHUFFLED)):
        rates = [switched_soon(watch(model, t, knobs), CUT) for t in (mixed, whole)]
        extra[name] = rates[0] - rates[1]
        extra[name + "_rates"] = rates
    extra["pass"] = extra["normal"] >= 0.10 and extra["shuffled"] <= extra["normal"] / 2
    return extra


def come_back(model: ThoughtBlocks, seed: int) -> dict[str, Any]:
    """Return how often the earlier thought is back after an interruption."""
    old, between, new = (dev_pieces(TEXTS, LENGTH, seed + k) for k in range(3))
    end, back = 128, 160
    same, other = old.clone(), old.clone()
    for text in (same, other):
        text[:, end:back] = between[:, end:back]
    same[:, back:] = old[:, end : end + LENGTH - back]
    other[:, back:] = new[:, end : end + LENGTH - back]
    result: dict[str, Any] = {}
    for name, knobs in (("normal", None), ("shuffled", SHUFFLED)):
        rates = []
        for text in (same, other):
            record = watch(model, text, knobs)
            recent = record.stage[:, end - 32 : end]
            counts = torch.stack([(recent == k).sum(1) for k in range(5)], 1)
            lead = counts[:, 1:].argmax(1) + 1
            used = counts[:, 1:].max(1).values > 0
            later = record.stage[:, back + START : back + START + 24] == lead[:, None]
            rates.append(mean_at(later, used[:, None].expand_as(later)))
        result[name], result[name + "_rates"] = rates[0] - rates[1], rates
    result["pass"] = result["normal"] >= 0.10 and result["shuffled"] <= result["normal"] / 2
    return result


def takeover_gain(record: Record) -> tuple[float, float, int]:
    """Return bits saved and entropy removed by the new thought, against the old, at takeovers."""
    moved = switches(record.stage) & (record.stage > 0)
    before = torch.roll(record.stage, 1, 1)
    pick = record.stage[..., None], before[..., None]
    bits = [record.each_bits.gather(2, p)[..., 0] for p in pick]
    entropy = [record.each_entropy.gather(2, p)[..., 0] for p in pick]
    count = int(moved.sum())
    return mean_at(bits[1] - bits[0], moved), mean_at(entropy[1] - entropy[0], moved), count


def aha(model: ThoughtBlocks, text: torch.Tensor) -> dict[str, Any]:
    """Return what a takeover does to the guess it happens on."""
    result: dict[str, Any] = {}
    for name, knobs in (("normal", None), ("shuffled", SHUFFLED)):
        saved, calmer, count = takeover_gain(watch(model, text, knobs))
        result[name] = {"bits_saved": saved, "entropy_removed": calmer, "takeovers": count}
    seen, mixed = result["normal"], result["shuffled"]
    result["pass"] = (
        seen["bits_saved"] >= 0.10
        and seen["entropy_removed"] >= 0.10
        and mixed["bits_saved"] <= seen["bits_saved"] / 2
    )
    return result


def boredom(model: ThoughtBlocks, seed: int) -> dict[str, Any]:
    """Return bits, ticks and surprise for a line shown again and again."""
    line = dev_pieces(TEXTS, LINE, seed)
    text = torch.cat([line] * TIMES + [line[:, : 1 + (256 - LINE * TIMES)]], 1)[:, :LENGTH]
    result: dict[str, Any] = {}
    for name, knobs in (("normal", None), ("forgetful", FORGETFUL)):
        seen = watch(model, text, knobs)
        surprise = seen.bits - seen.entropy
        rows = {"bits": seen.bits, "ticks": seen.ticks.float(), "surprise": surprise}
        result[name] = {
            key: [float(v[:, LINE * k : LINE * (k + 1)].mean()) for k in range(TIMES)]
            for key, v in rows.items()
        }
    first, last = (result["normal"]["bits"][k] for k in (0, TIMES - 1))
    ticks = result["normal"]["ticks"]
    fall = first - last
    kept = result["forgetful"]["bits"][0] - result["forgetful"]["bits"][-1]
    result["pass"] = last <= 0.8 * first and ticks[-1] <= 0.9 * ticks[0] and kept <= fall / 2
    return result


def wander(model: ThoughtBlocks, text: torch.Tensor) -> dict[str, Any]:
    """Return how the stage changes in quiet stretches, and whether surprise brings it back."""
    seen, steady = watch(model, text), watch(model, text, NO_TIRING)

    def quiet(record: Record) -> torch.Tensor:
        """Mark letters after a quiet stretch."""
        past = record.bits.unfold(1, WINDOW, 1).mean(-1)
        calm = torch.zeros_like(record.bits, dtype=torch.bool)
        calm[:, WINDOW:] = (past < past.quantile(QUIET))[:, : calm.shape[1] - WINDOW]
        return calm

    moved = switches(seen.stage)
    rate = mean_at(moved, quiet(seen))
    rate_steady = mean_at(switches(steady.stage), quiet(steady))
    big = seen.bits > seen.bits.quantile(TOP)
    returns: dict[bool, list[float]] = {True: [], False: []}
    for row, place in (moved & quiet(seen)).nonzero().tolist():
        if place + WINDOW >= seen.stage.shape[1]:
            continue
        ahead = slice(place + 1, place + 1 + WINDOW)
        old = seen.stage[row, place - 1]
        back = bool((seen.stage[row, ahead] == old).any())
        returns[bool(big[row, ahead].any())].append(float(back))
    means = {k: sum(v) / len(v) if v else float("nan") for k, v in returns.items()}
    gap = means[True] - means[False]
    result = {
        "quiet_switch_rate": rate,
        "quiet_switch_rate_no_tiring": rate_steady,
        "back_if_surprised": means[True],
        "back_if_not": means[False],
        "wanders": len(returns[True]) + len(returns[False]),
    }
    result["pass"] = bool(rate >= 0.01 and rate_steady <= rate / 2 and gap >= 0.10)
    return result


def main() -> None:
    """Run every test and save it."""
    torch.set_num_threads(THREADS)
    model, text = load_thoughts(), dev_pieces(TEXTS, LENGTH, 11)
    report = {
        "sanity": sanity(model, text),
        "hold": hold(model, text),
        "flip": flip(model, 21),
        "come_back": come_back(model, 31),
        "aha": aha(model, text),
        "boredom": boredom(model, 41),
        "wander": wander(model, text),
    }
    write_json(RESULTS / "behaviours.json", report)
    print(json.dumps(report, indent=1))
