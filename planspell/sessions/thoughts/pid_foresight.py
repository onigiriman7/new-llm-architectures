"""Exploratory: is D special at warning of trouble, or would P, I or the whole memory do as well?

Same texts, split, trouble (a letter costing the answer over 3 bits) and logistic probes as
d_foresight_controls.py. Both sides know the answer's entropy, the surprise of the letter just
read, whether it looked, which letter it is and its place in the word. Each readout is added in
turn: P, I or D (32 pairs each, as the model left them after the letter), P, I and D together,
or the 96 neurons themselves (the whole memory, unread). Gain is in area under the curve.
Limits, set before running (one seed, one model; exploratory):
1. D is special: two letters ahead, D's gain is at least 0.02 above both P's and I's.
2. The readout keeps the foresight: two letters ahead, P, I and D together gain at least the
   neurons' gain less 0.01.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from planspell.four_blocks import LOG2
from planspell.paths import RUNS
from planspell.run_files import write_json
from planspell.thought_blocks_five import Rule, StateFive, StepFive, ThoughtBlocksFive
from planspell.thought_blocks_four import GROUPS
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import RESULTS
from sessions.thoughts.d_foresight import LINE_BITS, LONG, SEED, TEXTS, WARM
from sessions.thoughts.d_foresight_controls import letter_columns
from sessions.thoughts.probes import BATCH, dev_pieces
from sessions.thoughts.train_five import CONFIG, NAME

AHEAD, GAIN, KEPT = (1, 2, 3), 0.02, 0.01
READOUTS = ("P", "I", "D", "PID", "neurons")


class Watching(ThoughtBlocksFive):
    """Version 5 that keeps P, I, D and its neurons after every letter."""

    kept: list[torch.Tensor]

    def letter(self, context: Any, place: int, letter: torch.Tensor, state: StateFive,
               rule: Rule) -> tuple[StateFive, StepFive]:
        """Read a letter as version 5 does, and keep the memory as it was left."""
        state, step = super().letter(context, place, letter, state, rule)
        p, i, _ = self.synchrony(state).chunk(GROUPS, -1)
        self.kept.append(torch.cat([p, i, state.change, state.neurons[:, 0]], -1))
        return state, step


@torch.no_grad()
def watch(model: Watching, text: torch.Tensor) -> dict[str, np.ndarray]:
    """Return what the answer cost and knew, and the memory, at every letter: texts, places."""
    found: dict[str, list[torch.Tensor]] = {key: [] for key in ("cost", "known", "memory")}
    for first in range(0, len(text), BATCH):
        piece, model.kept = text[first : first + BATCH], []
        steps, goal = model.run(piece[:, :-1])[1], piece[:, 1:, None]
        answer = torch.stack([step.answer for step in steps], 1)
        found["cost"].append(-answer.gather(-1, goal)[..., 0] / LOG2)
        found["known"].append(torch.stack([
            -(answer.exp() * answer).sum(-1) / LOG2,
            torch.stack([step.surprise for step in steps], 1),
            torch.stack([step.looked for step in steps], 1).float(),
        ], -1))
        found["memory"].append(torch.stack(model.kept, 1))
    return {key: torch.cat(value).numpy() for key, value in found.items()}


def readout(memory: np.ndarray, name: str) -> np.ndarray | None:
    """Return one readout of the memory, by name (None for nothing)."""
    pairs = memory.shape[-1] // 4  # P, I and D pairs, then as many neurons as all three
    spans = {"P": (0, pairs), "I": (pairs, 2 * pairs), "D": (2 * pairs, 3 * pairs),
             "PID": (0, 3 * pairs), "neurons": (3 * pairs, memory.shape[-1])}
    if name not in spans:
        return None
    begin, end = spans[name]
    return memory[..., begin:end]


def probe(seen: dict[str, np.ndarray], letters: np.ndarray, ahead: int, name: str) -> float:
    """Return the held-out area under the curve, knowing the basics and one readout."""
    end = seen["cost"].shape[1] - ahead + 1
    columns = [seen["known"][:, WARM:end], letters[:, WARM:end]]
    extra = readout(seen["memory"], name)
    if extra is not None:
        columns.append(extra[:, WARM:end])
    known = np.concatenate(columns, -1)
    trouble = seen["cost"][:, WARM + ahead - 1 :] > LINE_BITS
    half, width = len(known) // 2, known.shape[-1]
    fit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    fit.fit(known[:half].reshape(-1, width), trouble[:half].ravel())
    said = fit.predict_proba(known[half:].reshape(-1, width))[:, 1]
    return float(roc_auc_score(trouble[half:].ravel(), said))


def main() -> None:
    """Run every probe, and save them."""
    torch.set_num_threads(THREADS)
    model = Watching(CONFIG)
    model.load_state_dict(torch.load(RUNS / NAME / "model.pt", map_location="cpu"))
    text = dev_pieces(TEXTS, LONG + 1, SEED)
    seen, letters = watch(model.eval(), text), letter_columns(text)
    report: dict[str, Any] = {}
    for ahead in AHEAD:
        base = probe(seen, letters, ahead, "none")
        gains = {name: probe(seen, letters, ahead, name) - base for name in READOUTS}
        report[f"ahead_{ahead}"] = {"without": base, "gain": gains}
    two = report["ahead_2"]["gain"]
    report["d_special"] = {"pass": two["D"] >= max(two["P"], two["I"]) + GAIN}
    report["readout_keeps"] = {"pass": two["PID"] >= two["neurons"] - KEPT}
    write_json(RESULTS / "pid_foresight.json", report)
    print(json.dumps(report, indent=1))
