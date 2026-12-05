"""Tests of version 4: memory, the feeling, looking in sequence, confidence, and D.

Limits set before training version 4. Each passes only if every condition listed for it holds.
1. Memory matters: the answer is at least 0.05 bits better than intuition alone.
2. Hold: the carried memory saves at least 0.05 bits on the first 8 letters of a block against a
   memory wiped at every block (as in versions 1 to 3).
3. Feeling: on the fourth and later letters of a word, the feeling alone (tick 0, before seeing the
   text) is within 0.5 bits of the answer; and on a word's first letter its gap is at least 0.5
   bits and at least twice that on later letters (the feeling carries the word, the looks fetch
   what it cannot know).
4. Looks in sequence: on letters that use at least 2 looks, the second look lowers bits by at least
   0.05 against the first (each look fetches something the last one did not).
5. Confidence: a word's first letter uses at least 0.5 more looks than its fourth and later letters.
6. D reacts: over the 8 letters after a splice to another text, D is at least 1.5 times as large as
   at the same places without the splice.
7. Boredom (as before): a 40-letter line six times over: bits fall to at most 0.8 of the first time,
   looks to at most 0.9, and a memory wiped every 32 letters keeps at most half of the fall.
One seed. A pass means the behaviour exists in this model, not that it is useful.
"""

from __future__ import annotations

import json
from typing import Any, NamedTuple

import torch

from planspell.four_blocks import LOG2
from planspell.paths import RUNS
from planspell.run_files import write_json
from planspell.thought_blocks import Knobs
from planspell.thought_blocks_four import ThoughtBlocksFour, ThoughtConfigFour
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import BLOCK, CUT, LENGTH, LINE, RESULTS, START, TEXTS, TIMES
from sessions.thoughts.plan_probe import spot_in_word
from sessions.thoughts.probes import BATCH, dev_pieces, mean_at, spliced
from sessions.thoughts.train_four import BIG_NAME, CONFIGS, NAME

FORGETFUL = Knobs(forget_every=BLOCK)
SPOTS = {"first": 0, "second": 1, "third": 2}
LATER = 3  # the fourth letter of a word, and on


class Seen(NamedTuple):
    """What version 4 did, by texts and places (and ticks for tick_bits)."""

    bits: torch.Tensor  # of the answer
    tick_bits: torch.Tensor  # of the guess standing after each tick: texts, places, ticks
    looks: torch.Tensor
    change: torch.Tensor  # size of D
    alone: torch.Tensor  # bits of intuition alone


def load_four(name: str = NAME) -> ThoughtBlocksFour:
    """Load a trained version 4."""
    model = ThoughtBlocksFour(CONFIGS[name])
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    return model.eval()


@torch.no_grad()
def watch(model: ThoughtBlocksFour, text: torch.Tensor, knobs: Knobs | None = None) -> Seen:
    """Read texts (one letter more than whole blocks), and keep what happened."""
    parts = []
    for piece in text.split(BATCH):
        steps, goal = model.run(piece[:, :-1], knobs=knobs)[1], piece[:, 1:]
        guesses = torch.stack([step.guesses for step in steps], 2)  # ticks, texts, places, 256
        place = goal[None, ..., None].expand(len(guesses), -1, -1, 1)
        ticks = (-guesses.gather(-1, place)[..., 0] / LOG2).permute(1, 2, 0)
        starts = range(0, goal.shape[1], BLOCK)
        alone = torch.cat([model.habits(piece[:, i : i + BLOCK]) for i in starts], 1)
        parts.append((
            ticks[..., -1],
            ticks,
            torch.stack([step.ran[1:].sum(0) for step in steps], 1).float(),
            torch.stack([step.change.norm(dim=-1) for step in steps], 1),
            -alone.gather(-1, goal[..., None])[..., 0] / LOG2,
        ))
    return Seen(*[torch.cat(values) for values in zip(*parts)])


def by_spot(values: torch.Tensor, spot: torch.Tensor) -> dict[str, float]:
    """Return the mean at the first, second and third letters of words, and later ones."""
    found = {name: mean_at(values, spot == k) for name, k in SPOTS.items()}
    return {**found, "later": mean_at(values, spot >= LATER)}


def memory(seen: Seen, forgot: Seen) -> dict[str, Any]:
    """Return what the memory saves against intuition alone, and against a wiped memory."""
    places = torch.arange(seen.bits.shape[1])
    starts = ((places % BLOCK) < START) & (places >= BLOCK)
    saved = float((seen.alone - seen.bits).mean())
    held = float((forgot.bits - seen.bits)[:, starts].mean())
    return {
        "bits": float(seen.bits.mean()),
        "bits_alone": float(seen.alone.mean()),
        "matters": {"saved": saved, "pass": saved >= 0.05},
        "hold": {"saved_at_block_starts": held, "pass": held >= 0.05},
    }


def feeling(seen: Seen, spot: torch.Tensor) -> dict[str, Any]:
    """Return how close the feeling comes to the answer, by place in the word."""
    gap = seen.tick_bits[..., 0] - seen.bits
    result: dict[str, Any] = {
        "feeling_bits": by_spot(seen.tick_bits[..., 0], spot),
        "answer_bits": by_spot(seen.bits, spot),
        "gap": by_spot(gap, spot),
    }
    late, first = result["gap"]["later"], result["gap"]["first"]
    result["pass"] = late <= 0.5 and first >= max(0.5, 2 * late)
    return result


def in_sequence(seen: Seen) -> dict[str, Any]:
    """Return what the second look adds to the first, where both ran."""
    two = seen.looks >= 2
    gain = mean_at(seen.tick_bits[..., 1] - seen.tick_bits[..., 2], two)
    each = [float(seen.tick_bits[..., k].mean()) for k in range(seen.tick_bits.shape[-1])]
    share = [float((seen.looks == k).float().mean()) for k in range(seen.tick_bits.shape[-1])]
    return {"second_look_gain": gain, "bits_by_tick": each, "share_by_looks": share,
            "pass": gain >= 0.05}


def confidence(seen: Seen, spot: torch.Tensor) -> dict[str, Any]:
    """Return looks used by place in the word."""
    looks = by_spot(seen.looks, spot)
    return {"looks": looks, "pass": looks["first"] - looks["later"] >= 0.5}


def reacts(model: ThoughtBlocksFour, seed: int) -> dict[str, Any]:
    """Return the size of D after a splice, against the same places unspliced."""
    whole, mixed = spliced(LENGTH, CUT, TEXTS, seed)
    after = slice(CUT, CUT + START)
    sizes = [float(watch(model, text).change[:, after].mean()) for text in (mixed, whole)]
    before = float(watch(model, mixed).change[:, CUT - START : CUT].mean())
    ratio = sizes[0] / sizes[1]
    return {"spliced": sizes[0], "unspliced": sizes[1], "before_cut": before, "ratio": ratio,
            "pass": ratio >= 1.5}


def boredom(model: ThoughtBlocksFour, seed: int) -> dict[str, Any]:
    """Return bits and looks for a line shown again and again, with and without a wiped memory."""
    line = dev_pieces(TEXTS, LINE, seed)
    text = torch.cat([line] * TIMES + [line[:, : 1 + (256 - LINE * TIMES)]], 1)[:, :LENGTH]
    result: dict[str, Any] = {}
    for name, knobs in (("normal", None), ("forgetful", FORGETFUL)):
        seen = watch(model, text, knobs)
        rows = {"bits": seen.bits, "looks": seen.looks}
        result[name] = {
            key: [float(v[:, LINE * k : LINE * (k + 1)].mean()) for k in range(TIMES)]
            for key, v in rows.items()
        }
    bits, looks = result["normal"]["bits"], result["normal"]["looks"]
    forgot = result["forgetful"]["bits"]
    fall, kept = bits[0] - bits[-1], forgot[0] - forgot[-1]
    result["pass"] = bits[-1] <= 0.8 * bits[0] and looks[-1] <= 0.9 * looks[0] and kept <= fall / 2
    return result


def main(name: str = NAME, out: str = "behaviours_four.json") -> None:
    """Run every test on version 4, and save it."""
    torch.set_num_threads(THREADS)
    model, text = load_four(name), dev_pieces(TEXTS, LENGTH, 11)
    seen, spot = watch(model, text), spot_in_word(text[:, 1:])
    report: dict[str, Any] = memory(seen, watch(model, text, FORGETFUL))
    report["feeling"], report["in_sequence"] = feeling(seen, spot), in_sequence(seen)
    report["confidence"], report["d_reacts"] = confidence(seen, spot), reacts(model, 21)
    report["boredom"] = boredom(model, 41)
    write_json(RESULTS / out, report)
    print(json.dumps(report, indent=1))


def main_big() -> None:
    """Run every test on the long run of version 4 (same limits)."""
    main(BIG_NAME, "behaviours_four_big.json")
