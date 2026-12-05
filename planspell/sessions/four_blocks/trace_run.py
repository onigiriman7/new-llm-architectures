"""EXPLORATORY: show where the answer-only, memory-off, pick run loses information.

Scored on dev-A. The read-outs are small linear models fitted on train text afterwards; they
measure what can be read easily at a stage, not everything that is there.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from planspell.dataset import load_split
from planspell.four_blocks_loss import Costs
from planspell.run_files import write_json
from sessions.four_blocks.small_run import CONFIG, RESULTS, THREADS, dev_windows
from sessions.four_blocks.trace_parts import (
    Recorder,
    ShuffledInput,
    costs_of,
    features,
    forced,
    load_recorder,
)

NAME = "F_fresh_pick_answer_only_s0"
PROBE_WINDOWS, PROBE_STEPS, PROBE_BATCH = 4096, 3000, 512
SHOWN_WINDOWS, FIRST_SHOWN = [3, 40, 90], 8
TOP = 3


def train_windows() -> torch.Tensor:
    """Return random train windows, from a seed the training run did not use."""
    text, rng = load_split("train"), np.random.default_rng(1234)
    starts = rng.integers(0, len(text) - CONFIG.context, size=PROBE_WINDOWS)
    rows = np.stack([np.asarray(text[i : i + CONFIG.context]) for i in starts])
    return torch.from_numpy(rows.astype(np.int64))


def letter_counts(train: torch.Tensor, dev: torch.Tensor) -> dict[str, float]:
    """Return the bits of two models that only count: letters alone, and pairs of letters."""
    pairs = torch.full((256, 256), 0.02)
    pairs.index_put_(
        (train[:, :-1].flatten(), train[:, 1:].flatten()), torch.tensor(1.0), accumulate=True
    )
    singles = pairs.sum(0) / pairs.sum()
    given = pairs / pairs.sum(1, keepdim=True)
    before, after = dev[:, :-1].flatten(), dev[:, 1:].flatten()
    return {
        "frequencies_only": float(-singles[after].log2().mean()),
        "previous_letter_only": float(-given[before, after].log2().mean()),
    }


def read_out(
    train: torch.Tensor, goal: torch.Tensor, test: torch.Tensor, truth: torch.Tensor
) -> float:
    """Fit a linear read-out of the next byte and return its dev-A bits."""
    torch.manual_seed(0)
    centre, spread = train.mean(0), train.std(0) + 1e-6
    train, test = (train - centre) / spread, (test - centre) / spread
    layer = nn.Linear(train.shape[1], 256)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=3e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, PROBE_STEPS)
    for _ in range(PROBE_STEPS):
        rows = torch.randint(0, len(train), (PROBE_BATCH,))
        loss = functional.cross_entropy(layer(train[rows]), goal[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        return float(functional.cross_entropy(layer(test), truth)) / math.log(2)


def read_outs(model: Recorder, train: torch.Tensor, dev: torch.Tensor) -> dict[str, float]:
    """Return what can be read at each stage."""
    known, goal = features(model, train)
    tested, truth = features(model, dev)
    result = {}
    for name in known:
        result[name] = read_out(known[name], goal, tested[name], truth)
        print("read-out", name, round(result[name], 3), flush=True)
    return result


def swaps(model: Recorder, dev: torch.Tensor) -> dict[str, float]:
    """Return the bits after swapping one input of intuition between letters."""
    inner, width, pairs = model.intuition, CONFIG.width, CONFIG.pairs
    result = {"normal": float(costs_of(model, dev).answer.mean())}
    for name, first, last in (
        ("attention_swapped", 0, width),
        ("synchrony_swapped", width, width + pairs),
    ):
        model.intuition = ShuffledInput(inner, first, last)
        result[name] = float(costs_of(model, dev).answer.mean())
    model.intuition = inner
    return result


def choices(model: Recorder, dev: torch.Tensor) -> dict[str, Any]:
    """Compare awareness with always thinking, always looking, and the better of both."""
    costs: dict[str, Costs] = {"awareness": costs_of(model, dev)}
    for name, direction in (("always_think", 1.0), ("always_look", -1.0)):
        undo = forced(model, direction)
        costs[name] = costs_of(model, dev)
        undo()
    think, look = costs["always_think"].answer, costs["always_look"].answer
    result: dict[str, Any] = {name: float(c.answer.mean()) for name, c in costs.items()}
    result["better_of_two_with_hindsight"] = float(torch.minimum(think, look).mean())
    result["letters_where_look_wins_by_half_a_bit"] = float((think - look > 0.5).float().mean())
    result["letters_where_think_wins_by_half_a_bit"] = float((look - think > 0.5).float().mean())
    return result


@torch.no_grad()
def attention_habits(model: Recorder, dev: torch.Tensor) -> dict[str, Any]:
    """Return where attention lands and how much it moves from tick to tick."""
    model(dev[:64])
    parts = model.parts()
    time = dev.shape[1]
    weights = parts.weights.view(len(parts.weights), 64, time, time)
    place = torch.arange(time)
    back = (place[:, None] - place[None]).clamp(min=0)
    late = weights[:, :, time // 2 :]
    buckets = {"own letter": (0, 0), "1 back": (1, 1), "2-7 back": (2, 7), "8+ back": (8, time)}
    far = back[time // 2 :]
    share = {
        name: [float((w * ((far >= a) & (far <= b))).sum(-1).mean()) for w in late]
        for name, (a, b) in buckets.items()
    }
    moved = (weights[1:] - weights[:1]).abs().sum(-1).mean(dim=(1, 2)) / 2
    return {
        "share": share,
        "weight_moved_since_tick_1": [float(m) for m in moved],
        "query_change_vs_query": [float(q.mean()) for q in parts.query_change],
    }


@torch.no_grad()
def example(model: Recorder, window: torch.Tensor) -> dict[str, Any]:
    """Record every tick of every letter in one window."""
    letters = model(window[None])
    parts, time = model.parts(), len(window)
    rows = []
    for place in range(FIRST_SHOWN, time - 1):
        letter, truth = letters[place], int(window[place + 1])
        ticks = []
        for k in range(len(letter.ran)):
            top = letter.log_probs[k, 0].exp().topk(TOP)
            row = {
                "ran": bool(letter.ran[k, 0]),
                "bits": round(float(-letter.log_probs[k, 0, truth]) / math.log(2), 2),
                "sure": round(float(letter.confidence[k, 0]), 3),
                "think": bool(letter.think[k, 0] > 0.5),
                "top": [[int(i), round(float(p), 3)] for p, i in zip(*top)],
                "weights": [round(float(w), 3) for w in parts.weights[k, place, : place + 1]],
                "neurons": [round(float(n), 2) for n in parts.neurons[k, place, :64]],
            }
            ticks.append(row)
        rows.append({"place": place, "truth": truth, "ticks": ticks})
    return {"text": window.tolist(), "letters": rows}


def by_tick(model: Recorder, dev: torch.Tensor) -> list[float]:
    """Return the bits of each tick on its own."""
    total: list[torch.Tensor] = []
    with torch.no_grad():
        for text in dev.split(32):
            logs = torch.stack([x.log_probs for x in model(text)[:-1]], 2)
            goal = text[:, 1:][None, :, :, None].expand(len(logs), -1, -1, 1)
            total.append(-logs.gather(-1, goal).squeeze(-1) / math.log(2))
    return [float(b.mean()) for b in torch.cat(total, 1)]


def main() -> None:
    """Record everything and save it."""
    torch.set_num_threads(THREADS)
    model, dev, train = load_recorder(NAME), dev_windows(), train_windows()
    report = {
        "run": NAME,
        "by_tick": by_tick(model, dev),
        "swaps": swaps(model, dev),
        "choices": choices(model, dev),
        "attention": attention_habits(model, dev),
        "counting": letter_counts(train, dev),
        "read_outs": read_outs(model, train, dev),
        "examples": [example(model, dev[i]) for i in SHOWN_WINDOWS],
    }
    write_json(RESULTS / "trace_run.json", report)
    print({k: v for k, v in report.items() if k != "examples"})
