"""Exploratory: do version 2's thoughts hold a plan for the coming letters of a word?

Three looks at the trained model, on dev-A text from byte 1,000,000 on (no limits were set, so the
reading is exploratory). What would count as a sign of a plan, written before running:
1. Read-out: the thoughts add at least 0.05 bits to what attention found, for letters 2 to 4 ahead
   inside the current word, and more there than for letters in a later word (else it is topic).
2. Help along the word: a thought's help grows from the first letter of a word to later letters.
3. Forced speaker: a thought held on stage through whole words lowers bits on later letters of a
   word more than on first letters, against nobody on stage.
"""

from __future__ import annotations

import json
from typing import Any

import torch
from torch import nn
from torch.nn import functional

from planspell.four_blocks import LOG2
from planspell.thought_blocks import Knobs, State
from planspell.thought_blocks_two import ThoughtBlocksTwo, ThoughtConfigTwo
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import RESULTS
from sessions.thoughts.behaviours_two import load_two
from sessions.thoughts.probes import BATCH, dev_pieces, watch

TEXTS, TRAIN, LENGTH, SEED = 192, 128, 257, 13
READ_TEXTS, READ_TRAIN = 640, 512  # the first read-out (128 texts, MLP) overfit, so: more, linear
AHEAD = (1, 2, 4, 8)
STEPS, RATE, PICK = 3000, 1e-3, 1024
SPOTS = ("first", "second", "third", "later")


class Forced(ThoughtBlocksTwo):
    """Version 2 with one stage held fixed (0 is nobody)."""

    forced: int = 0

    def choose(self, state: State, dopamine: torch.Tensor, knobs: Knobs) -> State:
        """Feed and tire as usual, then put the forced speaker on stage."""
        state = super().choose(state, dopamine, knobs)
        return state._replace(stage=torch.full_like(state.stage, self.forced))


def is_letter(text: torch.Tensor) -> torch.Tensor:
    """Return where the bytes are ASCII letters."""
    lower = text | 32
    return (lower >= 97) & (lower <= 122)


def spot_in_word(text: torch.Tensor) -> torch.Tensor:
    """Return each byte's place in its word (0 first), or -1 where it is not a letter."""
    letters, spot = is_letter(text), torch.full_like(text, -1)
    run = torch.zeros(len(text), dtype=torch.long)
    for place in range(text.shape[1]):
        run = torch.where(letters[:, place], run + 1, torch.zeros_like(run))
        spot[:, place] = torch.where(letters[:, place], run - 1, -1)
    return spot


def word_number(text: torch.Tensor) -> torch.Tensor:
    """Return a count that rises at every gap between words."""
    gaps = ~is_letter(text)
    return torch.cumsum(gaps.long(), dim=1)


@torch.no_grad()
def features(model: ThoughtBlocksTwo, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return what attention found alone, and each thought's synchrony, at every letter."""
    found, held = [], []
    for piece in text.split(BATCH):
        mind, seen, sync = model.begin(len(piece)), [], []
        for start in range(0, piece.shape[1], model.config.context):
            block = piece[:, start : start + model.config.context]
            context = model.read(block)
            still = context.queries.new_zeros(block.numel(), model.config.width)
            seen.append(model.look_everywhere(context, still).view(*block.shape, -1))
            for place in range(block.shape[1]):
                mind = model.letter(context, place, block[:, place], mind, Knobs())[0]
                sync.append(model.quiet(mind.alpha / torch.sqrt(mind.beta)))
        found.append(torch.cat(seen, 1))
        held.append(torch.stack(sync, 1))
    return torch.cat(found), torch.cat(held)


def read_out(inputs: torch.Tensor, goal: torch.Tensor, train: torch.Tensor) -> torch.Tensor:
    """Fit a linear read-out on the training texts; return bits per place on all texts."""
    torch.manual_seed(SEED)
    size = inputs.shape[-1]
    net = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 256))
    optimizer = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.01)
    rows, aims = inputs[train].flatten(0, 1), goal[train].flatten()
    for _ in range(STEPS):
        pick = torch.randint(0, len(rows), (PICK,))
        loss = functional.cross_entropy(net(rows[pick]), aims[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        said = functional.log_softmax(net(inputs), -1)
        return -said.gather(-1, goal[..., None])[..., 0] / LOG2


def read_outs(model: ThoughtBlocksTwo, text: torch.Tensor) -> dict[str, Any]:
    """Return how much the thoughts add, letters ahead, inside the word and beyond it."""
    found, held = features(model, text[:, :-1])
    test = torch.arange(len(text)) >= READ_TRAIN
    words, result = word_number(text), {}
    for ahead in AHEAD:
        width = text.shape[1] - 1 - ahead
        goal = text[:, ahead : ahead + width]
        same = (words[:, ahead : ahead + width] == words[:, :width]) & is_letter(goal)
        base = found[:, :width]
        everything = torch.cat([base, held[:, :width].flatten(2)], -1)
        named = {"attention": base, "all_thoughts": everything}
        for k in range(held.shape[2]):
            named[f"thought_{k + 1}"] = torch.cat([base, held[:, :width, k]], -1)
        every = {name: read_out(values, goal, ~test) for name, values in named.items()}
        bits = {name: values[test] for name, values in every.items()}
        inside, later = same[test], ~same[test] & is_letter(goal[test])
        row: dict[str, Any] = {
            "train_bits": {name: float(values[~test].mean()) for name, values in every.items()}
        }
        for name, values in bits.items():
            gain = values if name == "attention" else bits["attention"] - values
            row[name] = {"inside": float(gain[inside].mean()), "later": float(gain[later].mean())}
        result[f"ahead_{ahead}"] = row
        print(ahead, json.dumps(row), flush=True)
    return result


def by_spot(values: torch.Tensor, spot: torch.Tensor) -> dict[str, float]:
    """Return the mean of the values at the first, second, third and later letters of words."""
    masks = [spot == 0, spot == 1, spot == 2, spot >= 3]
    return {name: float(values[mask].mean()) for name, mask in zip(SPOTS, masks)}


def help_along(model: ThoughtBlocksTwo, text: torch.Tensor) -> dict[str, Any]:
    """Return each thought's help over intuition alone, by place in the word."""
    seen, spot = watch(model, text), spot_in_word(text[:, 1:])
    saving = seen.each_bits[..., :1] - seen.each_bits[..., 1:]
    result = {f"thought_{k + 1}": by_spot(saving[..., k], spot) for k in range(saving.shape[-1])}
    result["on_stage"] = by_spot(seen.each_bits[..., 0] - seen.bits, spot)
    return result


def forced(text: torch.Tensor) -> dict[str, Any]:
    """Return bits by place in the word with each thought held on stage, against nobody."""
    model = Forced(ThoughtConfigTwo())
    model.load_state_dict(load_two().state_dict())
    model.eval()
    spot, bits = spot_in_word(text[:, 1:]), []
    for speaker in range(1 + model.config.thoughts):
        model.forced = speaker
        bits.append(watch(model, text).bits)
    result = {"nobody_bits": by_spot(bits[0], spot)}
    for k in range(1, len(bits)):
        result[f"thought_{k}_saves"] = by_spot(bits[0] - bits[k], spot)
    return result


def main_read_out() -> None:
    """Run the read-out again, on more texts, keeping the other two looks."""
    torch.set_num_threads(THREADS)
    path = RESULTS / "plan_probe.json"
    report = json.loads(path.read_text())
    report["first_read_out_overfit"] = report.pop("read_out")
    report["read_out"] = read_outs(load_two(), dev_pieces(READ_TEXTS, LENGTH, SEED))
    path.write_text(json.dumps(report, indent=1))


def main() -> None:
    """Run the three looks and save them."""
    torch.set_num_threads(THREADS)
    model, text = load_two(), dev_pieces(TEXTS, LENGTH, SEED)
    report = {"help_along_the_word": help_along(model, text[TRAIN:])}
    print(json.dumps(report, indent=1), flush=True)
    report["forced_speaker"] = forced(text[TRAIN:])
    print(json.dumps(report["forced_speaker"], indent=1), flush=True)
    report["read_out"] = read_outs(model, text)
    (RESULTS / "plan_probe.json").write_text(json.dumps(report, indent=1))
