"""EXPLORATORY, after seeing the small run: are the ticks gambling on different letters?

The loss pays half for the cheapest tick, known only afterwards. Ticks that bet on different
letters make that term small without making any single answer good. If so, the ticks disagree, each
tick alone is poor, and averaging them (which needs no hindsight) is much better than the answer.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from planspell.paths import RUNS
from planspell.run_files import write_json
from sessions.four_blocks.look_inside import BATCH, Probe, load_probe
from sessions.four_blocks.small_run import RESULTS, THREADS, dev_windows, with_threshold


@torch.no_grad()
def collect(model: Probe, windows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return log probabilities of every tick, confidences, and the true bytes."""
    log_probs, confidence, truth = [], [], []
    for first in range(0, len(windows), BATCH):
        text = windows[first : first + BATCH]
        letters = model(text)[:-1]
        log_probs.append(torch.stack([x.log_probs for x in letters], 2))
        confidence.append(torch.stack([x.confidence for x in letters], 2))
        truth.append(text[:, 1:])
    return torch.cat(log_probs, 1), torch.cat(confidence, 1), torch.cat(truth)


def report_ticks(
    log_probs: torch.Tensor, confidence: torch.Tensor, truth: torch.Tensor
) -> dict[str, Any]:
    """Return how alike the ticks are and what simple combinations of them would score."""
    index = truth[None, ..., None].expand(len(log_probs), -1, -1, 1)
    bits = -log_probs.gather(-1, index).squeeze(-1) / math.log(2)
    guesses = log_probs.argmax(-1)
    best = bits.argmin(0)
    average = torch.logsumexp(log_probs, dim=0) - math.log(len(log_probs))
    mixed = -average.gather(-1, truth[..., None]).squeeze(-1) / math.log(2)
    chosen = confidence.argmax(0, keepdim=True)
    last = bits[-1]
    pairs = [(i, j) for i in range(len(bits)) for j in range(i + 1, len(bits))]
    disagree = [float((guesses[i] != guesses[j]).float().mean()) for i, j in pairs]
    return {
        "bits_by_tick": [float(b.mean()) for b in bits],
        "best_tick_is": [float((best == k).float().mean()) for k in range(len(bits))],
        "top_letter_disagreement_between_ticks": sum(disagree) / len(disagree),
        "best_tick_with_hindsight": float(bits.min(0).values.mean()),
        "most_confident_tick": float(bits.gather(0, chosen).mean()),
        "last_tick": float(last.mean()),
        "average_of_all_ticks": float(mixed.mean()),
    }


def main() -> None:
    """Compare the ticks of every finished run and save the numbers."""
    torch.set_num_threads(THREADS)
    windows = dev_windows()
    for name in ("F_small", "F_answer_only"):
        if not (RUNS / name / "model.pt").exists():
            continue
        model = load_probe(name)
        with_threshold(model, 2.0)  # every letter takes every tick
        result = report_ticks(*collect(model, windows))
        write_json(RESULTS / f"tick_disagreement_{name}.json", result)
        print(name, result)
