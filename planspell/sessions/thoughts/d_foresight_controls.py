"""Exploratory, after the fact: is D's warning two letters ahead only the letter it just read?

d_foresight.py found D adds 0.11 to warning of trouble two letters ahead. In version 4, D tracked
the letter that just arrived; and which letter it is (a space, say) already tells where a word
starts. So the same probes again, with what the letter is and where it stands in its word given
to both sides. Same texts, split and fits as d_foresight.py. No limits: decided after seeing the
first result, so only a reading, not a test.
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

from planspell.run_files import write_json
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import RESULTS
from sessions.thoughts.behaviours_five import load_five
from sessions.thoughts.d_foresight import LINE_BITS, LONG, SEED, TEXTS, WARM, Watched, watch
from sessions.thoughts.plan_probe import spot_in_word
from sessions.thoughts.probes import dev_pieces

SPOTS = 6  # places in a word told apart: between words, then 0 to 4, then later


def letter_columns(text: torch.Tensor) -> np.ndarray:
    """Return, for every letter read, which letter it is and its place in the word, one-hot."""
    read = text[:, :-1]
    spot = spot_in_word(read).clamp(-1, SPOTS - 2) + 1
    return np.concatenate([
        torch.nn.functional.one_hot(read.long(), 256).numpy(),
        torch.nn.functional.one_hot(spot.long(), SPOTS).numpy(),
    ], -1).astype(np.float32)


def probe(seen: Watched, letters: np.ndarray, ahead: int, with_d: bool) -> float:
    """Return the held-out area under the curve, the letter and its place known to both sides."""
    end = seen.cost.shape[1] - ahead + 1
    columns = [value[:, WARM:end, None] for value in (seen.entropy, seen.surprise, seen.looked)]
    columns.append(letters[:, WARM:end])
    if with_d:
        columns.append(seen.change[:, WARM:end])
    known = np.concatenate(columns, -1)
    trouble = seen.cost[:, WARM + ahead - 1 :] > LINE_BITS
    half, width = len(known) // 2, known.shape[-1]
    fit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    fit.fit(known[:half].reshape(-1, width), trouble[:half].ravel())
    said = fit.predict_proba(known[half:].reshape(-1, width))[:, 1]
    return float(roc_auc_score(trouble[half:].ravel(), said))


def main() -> None:
    """Run the controlled probes, and save them."""
    torch.set_num_threads(THREADS)
    text = dev_pieces(TEXTS, LONG + 1, SEED)
    seen, letters = watch(load_five(), text), letter_columns(text)
    report: dict[str, Any] = {}
    for name, ahead in (("next", 1), ("two_ahead", 2)):
        report[name] = {"without_d": probe(seen, letters, ahead, False),
                        "with_d": probe(seen, letters, ahead, True)}
    write_json(RESULTS / "d_foresight_controls.json", report)
    print(json.dumps(report, indent=1))
