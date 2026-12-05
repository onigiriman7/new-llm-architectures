"""Tests of version 5: does it write by feel, and look back only when it loses the thread?

Limits set before training version 5. Each passes only if every condition listed for it holds.
Texts: the 128 dev-A texts of 256 letters of the version 4 tests (seed 11), unless said otherwise.
A letter "looks" when attention reads at it, to write the letter after it.
1. Dynamics add what the record can't: with every letter looking, the carried memory writes at
   least 0.05 bits better than a memory started fresh at every letter.
2. Writes by feel: at its own line, at most 40% of letters look, and its bits are within 0.05 of
   the same model looking at every letter.
3. Looks back where the thread breaks: letters that start a word look at least twice as often as
   the third and later letters of a word.
4. Spells confidently: looking only at word starts and between words (never inside a word), the
   bits on the fourth and later letters of words are within 0.5 of looking at every letter.
5. No trance: on 32 texts of 4,096 letters (seed 17), no stretch of 512 letters is more than 0.10
   bits worse than the first.
6. Losing the thread brings a look: over the 8 letters after a splice to another text, letters look
   at least twice as often as at the same places unspliced.
7. Fair comparison: its bits are no worse than those of the plain transformer of the same steps
   that sees the same record (plain_record.py), on the same texts.
One seed. A pass means the behaviour exists in this model, not that it is useful.
"""

from __future__ import annotations

import json
from typing import Any, NamedTuple

import torch

from planspell.four_blocks import LOG2
from planspell.paths import RUNS
from planspell.run_files import write_json
from planspell.thought_blocks_five import Reading, ThoughtBlocksFive
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import CUT, LENGTH, RESULTS, START, TEXTS
from sessions.thoughts.plain_record import chunked_bits, load_plain
from sessions.thoughts.plan_probe import spot_in_word
from sessions.thoughts.probes import BATCH, dev_pieces, mean_at, spliced
from sessions.thoughts.train_five import CONFIG, NAME

ALWAYS, FRESH_EACH = Reading(line=0.0), Reading(line=0.0, forget_every=1)
LONG_TEXTS, LONG, PART = 32, 4096, 512
LATER_LOOK, LATER_GUESS = 2, 3  # third letter of a word on (as looker); fourth on (as guessed)


class Seen(NamedTuple):
    """What version 5 did, by texts and places."""

    bits: torch.Tensor  # of the answer
    feeling: torch.Tensor  # bits of the feeling
    looked: torch.Tensor


def load_five(name: str = NAME) -> ThoughtBlocksFive:
    """Load a trained version 5."""
    model = ThoughtBlocksFive(CONFIG)
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    return model.eval()


def part_of(reading: Reading, first: int) -> torch.Tensor | None:
    """Return the forced looks of one batch of texts, if any."""
    return None if reading.forced is None else reading.forced[first : first + BATCH]


@torch.no_grad()
def watch(model: ThoughtBlocksFive, text: torch.Tensor, reading: Reading | None = None) -> Seen:
    """Read texts (one letter more than is guessed), and keep what happened."""
    parts = []
    for first in range(0, len(text), BATCH):
        piece = text[first : first + BATCH]
        mine = None if reading is None else reading._replace(forced=part_of(reading, first))
        steps, goal = model.run(piece[:, :-1], None, mine)[1], piece[:, 1:, None]
        answer = torch.stack([step.answer for step in steps], 1)
        feeling = torch.stack([step.feeling for step in steps], 1)
        parts.append((
            -answer.gather(-1, goal)[..., 0] / LOG2,
            -feeling.gather(-1, goal)[..., 0] / LOG2,
            torch.stack([step.looked for step in steps], 1).float(),
        ))
    return Seen(*[torch.cat(values) for values in zip(*parts)])


def dynamics(model: ThoughtBlocksFive, text: torch.Tensor, always: Seen) -> dict[str, Any]:
    """Return what the carried memory saves when every letter looks."""
    saved = float((watch(model, text, FRESH_EACH).bits - always.bits).mean())
    return {"saved_over_fresh_memory": saved, "pass": saved >= 0.05}


def by_feel(seen: Seen, always: Seen) -> dict[str, Any]:
    """Return how often it looks, and what not looking costs."""
    share, cost = float(seen.looked.mean()), float((seen.bits - always.bits).mean())
    return {"bits": float(seen.bits.mean()), "bits_always_looking": float(always.bits.mean()),
            "feeling_bits": float(seen.feeling.mean()), "look_share": share,
            "cost_of_not_looking": cost, "pass": share <= 0.40 and cost <= 0.05}


def where_it_looks(seen: Seen, text: torch.Tensor) -> dict[str, Any]:
    """Return how often letters look, by their place in the word."""
    spot = spot_in_word(text[:, :-1])
    rates = {f"spot_{k}": mean_at(seen.looked, spot == k) for k in range(LATER_LOOK)}
    rates["between_words"] = mean_at(seen.looked, spot < 0)
    rates["later"] = mean_at(seen.looked, spot >= LATER_LOOK)
    return {"look_rate": rates, "pass": rates["spot_0"] >= 2 * rates["later"]}


def spells(model: ThoughtBlocksFive, text: torch.Tensor, always: Seen) -> dict[str, Any]:
    """Return the cost of looking only at word starts, on the later letters of words."""
    forced = spot_in_word(text[:, :-1]) <= 0
    seen = watch(model, text, Reading(line=0.0, forced=forced))
    later = spot_in_word(text[:, 1:]) >= LATER_GUESS
    gap = mean_at(seen.bits - always.bits, later)
    return {"bits_later_letters": mean_at(seen.bits, later),
            "bits_later_letters_always_looking": mean_at(always.bits, later),
            "gap": gap, "look_share": float(seen.looked.mean()), "pass": gap <= 0.5}


def no_trance(model: ThoughtBlocksFive) -> dict[str, Any]:
    """Return bits by stretches of 512 letters over long texts, the memory never reset."""
    seen = watch(model, dev_pieces(LONG_TEXTS, LONG + 1, 17))
    parts = [float(seen.bits[:, i : i + PART].mean()) for i in range(0, LONG, PART)]
    looks = [float(seen.looked[:, i : i + PART].mean()) for i in range(0, LONG, PART)]
    return {"bits_by_512": parts, "looks_by_512": looks, "pass": max(parts) <= parts[0] + 0.10}


def wakes(model: ThoughtBlocksFive, seed: int) -> dict[str, Any]:
    """Return how often letters look after a splice, against the same places unspliced."""
    whole, mixed = spliced(LENGTH, CUT, TEXTS, seed)
    after = slice(CUT, CUT + START)
    rates = [float(watch(model, text).looked[:, after].mean()) for text in (mixed, whole)]
    return {"spliced": rates[0], "unspliced": rates[1],
            "pass": rates[0] >= 2 * rates[1] and rates[0] > 0}


def fair(seen: Seen, text: torch.Tensor) -> dict[str, Any]:
    """Return its bits against the plain transformer that sees the same record."""
    plain = float(chunked_bits(load_plain(), text).mean())
    mine = float(seen.bits.mean())
    return {"bits": mine, "plain_bits": plain, "pass": mine <= plain}


def main() -> None:
    """Run every test on version 5, and save it."""
    torch.set_num_threads(THREADS)
    model, text = load_five(), dev_pieces(TEXTS, LENGTH, 11)
    seen, always = watch(model, text), watch(model, text, ALWAYS)
    report: dict[str, Any] = {"dynamics": dynamics(model, text, always)}
    report["by_feel"], report["where_it_looks"] = by_feel(seen, always), where_it_looks(seen, text)
    report["spells"], report["no_trance"] = spells(model, text, always), no_trance(model)
    report["wakes"], report["fair"] = wakes(model, 21), fair(seen, text)
    report["passed"] = sum(part["pass"] for part in report.values())
    write_json(RESULTS / "behaviours_five.json", report)
    print(json.dumps(report, indent=1))
