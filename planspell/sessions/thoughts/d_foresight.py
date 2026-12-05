"""Exploratory: does D, how fast the memory is changing, warn of surprise before it comes?

Version 5 is read at its own line on 96 dev-A texts of 1,024 letters (seed 29), memory carried; the
first 64 letters of each are left out as warm-up. At each letter t, before the next letter
arrives, the model has: the entropy of its answer (its own doubt), the surprise of letter t, whether
it looked, and D (how far the 32 D pairs moved this letter). Trouble is the next letter costing the
answer more than 3 bits (what makes the model look), or the letter after it (two ahead).
Probes are logistic fits on the first 48 texts, scored on the other 48, by area under the curve.
Limits, set before running (one seed, one model; exploratory):
1. D as a gate: the size of D alone, unfitted, warns of next-letter trouble at least as well as the
   entropy of the answer (bigger D means trouble).
2. D adds: entropy, surprise and looked with D score at least 0.02 above them without D.
3. Foresight: the same as 2, for trouble two letters ahead.
"""

from __future__ import annotations

import json
from typing import Any, NamedTuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from planspell.four_blocks import LOG2
from planspell.run_files import write_json
from planspell.thought_blocks_five import ThoughtBlocksFive
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import RESULTS
from sessions.thoughts.behaviours_five import load_five
from sessions.thoughts.probes import BATCH, dev_pieces

TEXTS, LONG, WARM, SEED, LINE_BITS, GAIN = 96, 1024, 64, 29, 3.0, 0.02


class Watched(NamedTuple):
    """What version 5 knew at each letter, and what the next letter cost: texts by places."""

    cost: np.ndarray  # bits the answer paid for the next letter
    entropy: np.ndarray  # of the answer, in bits
    surprise: np.ndarray  # bits paid for this letter
    looked: np.ndarray
    change: np.ndarray  # texts, places, 32: how far the D pairs moved


@torch.no_grad()
def watch(model: ThoughtBlocksFive, text: torch.Tensor) -> Watched:
    """Read texts (one letter more than is guessed) at the model's own line."""
    parts = []
    for first in range(0, len(text), BATCH):
        piece = text[first : first + BATCH]
        steps, goal = model.run(piece[:, :-1])[1], piece[:, 1:, None]
        answer = torch.stack([step.answer for step in steps], 1)
        parts.append((
            -answer.gather(-1, goal)[..., 0] / LOG2,
            -(answer.exp() * answer).sum(-1) / LOG2,
            torch.stack([step.surprise for step in steps], 1),
            torch.stack([step.looked for step in steps], 1).float(),
            torch.stack([step.change for step in steps], 1),
        ))
    return Watched(*[torch.cat(values).numpy() for values in zip(*parts)])


def features(seen: Watched, ahead: int, with_d: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return what is known at each letter, and whether trouble comes `ahead` letters on."""
    end = seen.cost.shape[1] - ahead + 1
    known = [seen.entropy, seen.surprise, seen.looked]
    columns = [value[:, WARM:end, None] for value in known]
    if with_d:
        columns.append(seen.change[:, WARM:end])
    trouble = seen.cost[:, WARM + ahead - 1 :] > LINE_BITS
    return np.concatenate(columns, -1), trouble


def probe(seen: Watched, ahead: int, with_d: bool) -> float:
    """Return the held-out area under the curve of a logistic fit."""
    known, trouble = features(seen, ahead, with_d)
    half = len(known) // 2
    fit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    fit.fit(known[:half].reshape(-1, known.shape[-1]), trouble[:half].ravel())
    said = fit.predict_proba(known[half:].reshape(-1, known.shape[-1]))[:, 1]
    return float(roc_auc_score(trouble[half:].ravel(), said))


def single(seen: Watched) -> dict[str, float]:
    """Return the area under the curve of each signal alone, unfitted, for next-letter trouble."""
    trouble = seen.cost[:, WARM:] > LINE_BITS
    size = np.linalg.norm(seen.change, axis=-1)
    signals = {"entropy": seen.entropy, "surprise_now": seen.surprise, "size_of_d": size}
    return {name: float(roc_auc_score(trouble.ravel(), value[:, WARM:].ravel()))
            for name, value in signals.items()}


def main() -> None:
    """Run the probes on version 5, and save them."""
    torch.set_num_threads(THREADS)
    seen = watch(load_five(), dev_pieces(TEXTS, LONG + 1, SEED))
    alone = single(seen)
    size = np.linalg.norm(seen.change, axis=-1)[:, WARM:].ravel()
    report: dict[str, Any] = {
        "trouble_share": float((seen.cost[:, WARM:] > LINE_BITS).mean()),
        "alone": alone,
        "d_size_with_surprise_now": float(np.corrcoef(size, seen.surprise[:, WARM:].ravel())[0, 1]),
        "gate": {"pass": alone["size_of_d"] >= alone["entropy"]},
    }
    for name, ahead in (("adds", 1), ("foresight", 2)):
        without, with_d = probe(seen, ahead, False), probe(seen, ahead, True)
        report[name] = {"without_d": without, "with_d": with_d,
                        "pass": with_d >= without + GAIN}
    write_json(RESULTS / "d_foresight.json", report)
    print(json.dumps(report, indent=1))
