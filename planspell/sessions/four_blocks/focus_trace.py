"""EXPLORATORY: why did reasoning not learn? Looks inside the three H_ runs. No training.

Scored on dev-A. The read-outs are small nets fitted on train text afterwards: they measure what can
be read from a stage by a net like intuition, not everything that is there.
"""

from __future__ import annotations

import json
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional

from planspell.paths import RUNS
from planspell.plain_model import PlainTransformer
from planspell.run_files import write_json
from sessions.four_blocks.focus_parts import BATCH, FocusRecorder, costs_with, load_focus
from sessions.four_blocks.habit_first_runs import RUN_PLANS
from sessions.four_blocks.small_run import PLAIN_LAYERS, RESULTS, THREADS, CONFIG, dev_windows
from sessions.four_blocks.trace_parts import forced
from sessions.four_blocks.trace_run import train_windows

MODES = ("silent", "synchrony_swapped", "focus_even", "focus_swapped", "attention_swapped")
HIDDEN, STEPS, ROWS, FIT_RATE = 256, 3000, 512, 3e-3
SIGNAL = ("gradient_attention", "gradient_reason", "gradient_intuition", "gradient_awareness")
SEED = 0


def signals(name: str) -> list[dict[str, Any]]:
    """Return the size of each block's learning signal through training."""
    rows = [json.loads(line) for line in (RUNS / name / "log.jsonl").open()]
    kept = [row for row in rows if "gradient_reason" in row]
    return [{"step": r["step"], "phase": r["phase"], **{k: r[k] for k in SIGNAL}} for r in kept]


def disturbed(name: str, dev: torch.Tensor) -> dict[str, float]:
    """Return the bits with one thing changed at a time."""
    model = load_focus(name)
    result = {"normal": float(costs_with(model, dev).answer.mean())}
    for mode in MODES:
        result[mode] = float(costs_with(model, dev, mode).answer.mean())
    for label, direction in (("always_refocus", 1.0), ("always_look", -1.0)):
        undo = forced(model, direction)
        result[label] = float(costs_with(model, dev).answer.mean())
        undo()
    if RUN_PLANS[name][0].memory:
        fresh = load_focus(name, memory=False)
        result["mind_reset_each_letter"] = float(costs_with(fresh, dev).answer.mean())
    return result


def relative(change: torch.Tensor, base: torch.Tensor) -> list[float]:
    """Return the average size of a change against a base, for each tick."""
    return [float(x) for x in (change.norm(dim=-1) / base.norm(dim=-1)).mean(dim=(1, 2))]


@torch.no_grad()
def inside(name: str, dev: torch.Tensor) -> dict[str, Any]:
    """Return how much each thing moves from tick to tick, and how loud reason is."""
    model, time = load_focus(name), dev.shape[1]
    model(dev[:BATCH])
    seen, synchrony, focus, stay = (
        model.by_tick(k, time) for k in ("seen", "synchrony", "focus", "stay")
    )
    intuition = model.intuition
    heard = intuition.hear(focus * intuition.quiet(synchrony))
    base = intuition.see(seen)
    share = focus / focus.sum(-1, keepdim=True)
    listened = torch.exp(-(share * (share + 1e-9).log()).sum(-1))
    return {
        "reason_loudness_vs_attention": relative(heard, base),
        "attention_change_since_tick_1": relative(seen - seen[:1], seen[:1]),
        "synchrony_change_since_tick_1": relative(synchrony - synchrony[:1], synchrony[:1]),
        "focus_difference_between_letters": relative(focus - focus.mean((1, 2), True), focus),
        "pairs_listened_to": [float(x) for x in listened.mean(dim=(1, 2))],
        "refocus_share": [float(x) for x in stay.mean(dim=(1, 2))],
        "hear_weight_size": float(intuition.hear.weight.norm()),
    }


def ticks_alone(name: str, dev: torch.Tensor) -> dict[str, list[float]]:
    """Return the bits of each tick on its own, and how often each is the answer."""
    model, bits, picked = load_focus(name), [], []
    model.keep = False
    with torch.no_grad():
        for text in dev.split(BATCH):
            letters = model(text)[:-1]
            logs = torch.stack([x.log_probs for x in letters], 2)
            goal = text[:, 1:][None, :, :, None].expand(len(logs), -1, -1, 1)
            bits.append(-logs.gather(-1, goal).squeeze(-1) / math.log(2))
            ran = torch.stack([x.ran for x in letters], 2)
            sure = torch.stack([x.confidence for x in letters], 2).masked_fill(~ran, -1.0)
            picked.append(sure.argmax(0))
    each, chosen = torch.cat(bits, 1), torch.cat(picked)
    ticks = range(len(each))
    return {
        "bits": [float(b.mean()) for b in each],
        "answer_share": [float((chosen == k).float().mean()) for k in ticks],
    }


@torch.no_grad()
def known(model: FocusRecorder, windows: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return what was seen and what reason made of it, for every letter but the last."""
    kept: dict[str, list[torch.Tensor]] = {}
    for text in windows.split(BATCH):
        model(text)
        seen = model.by_tick("seen", text.shape[1])[:, :, :-1].flatten(1, 2)
        synchrony = model.by_tick("synchrony", text.shape[1])[:, :, :-1].flatten(1, 2)
        values = {"seen": seen[0], "reason": synchrony[-1]}
        values["both"] = torch.cat([seen[0], synchrony[-1]], -1)
        values["every_look"] = seen.transpose(0, 1).flatten(1)
        for name, value in values.items():
            kept.setdefault(name, []).append(value)
    return {name: torch.cat(values) for name, values in kept.items()}


def read_out(known_rows: tuple[torch.Tensor, ...], goals: tuple[torch.Tensor, ...]) -> float:
    """Fit a one-hidden-layer net on train rows and return its dev-A bits."""
    torch.manual_seed(SEED)
    (train, test), (goal, truth) = known_rows, goals
    centre, spread = train.mean(0), train.std(0) + 1e-6
    train, test = (train - centre) / spread, (test - centre) / spread
    net = nn.Sequential(nn.Linear(train.shape[1], HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 256))
    optimizer = torch.optim.AdamW(net.parameters(), lr=FIT_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
    for _ in range(STEPS):
        rows = torch.randint(0, len(train), (ROWS,))
        loss = functional.cross_entropy(net(train[rows]), goal[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        return float(functional.cross_entropy(net(test), truth)) / math.log(2)


def read_outs(name: str, train: torch.Tensor, dev: torch.Tensor) -> dict[str, float]:
    """Return what a fresh net can read from attention, from reason, and from both."""
    model = load_focus(name)
    fitted, tested = known(model, train), known(model, dev)
    goals = (train[:, 1:].flatten(), dev[:, 1:].flatten())
    return {key: read_out((fitted[key], tested[key]), goals) for key in fitted}


@torch.no_grad()
def by_letter_kind(dev: torch.Tensor) -> dict[str, Any]:
    """Return where the bits are lost: first letters of words, and the rest."""
    plain = PlainTransformer(PLAIN_LAYERS, CONFIG.context)
    plain.load_state_dict(torch.load(RUNS / "L_plain" / "model.pt", map_location="cpu"))
    logits = plain.eval()(dev)[:, :-1].flatten(0, 1)
    goal, before = dev[:, 1:].flatten(), dev[:, :-1].flatten()
    table = {"plain": functional.cross_entropy(logits, goal, reduction="none") / math.log(2)}
    for name in RUN_PLANS:
        costs = costs_with(load_focus(name), dev)
        table[name] = costs.answer.flatten()
        table[name + "_first_tick"] = costs.first.flatten()
    letter = ((goal | 32) >= ord("a")) & ((goal | 32) <= ord("z"))
    earlier = ((before | 32) >= ord("a")) & ((before | 32) <= ord("z"))
    kinds = {"word_start": letter & ~earlier, "inside_word": letter & earlier, "other": ~letter}
    result: dict[str, Any] = {"share": {k: float(m.float().mean()) for k, m in kinds.items()}}
    for name, bits in table.items():
        result[name] = {kind: float(bits[mask].mean()) for kind, mask in kinds.items()}
    return result


def main() -> None:
    """Measure everything and save it."""
    torch.set_num_threads(THREADS)
    dev, train = dev_windows(), train_windows()
    report: dict[str, Any] = {"by_letter_kind": by_letter_kind(dev)}
    print(json.dumps(report), flush=True)
    for name in RUN_PLANS:
        report[name] = {
            "signals": signals(name),
            "disturbed": disturbed(name, dev),
            "inside": inside(name, dev),
            "ticks": ticks_alone(name, dev),
            "read_outs": read_outs(name, train, dev),
        }
        print(name, {k: v for k, v in report[name].items() if k != "signals"}, flush=True)
    write_json(RESULTS / "focus_trace.json", report)
