"""Train the session 0 models: a learning-rate sweep, then 4, 5 and 6 layers.

Rule fixed in advance: the sweep uses the 4-layer model with seed 100 and picks the lowest dev-A
score. If the best rate is at an edge, one more rate beyond that edge is tried.
"""

from __future__ import annotations

from typing import Any

from planspell.paths import RUNS, SESSION_0_RESULTS
from planspell.run_files import read_json, write_json
from planspell.training import TrainingConfig, train

SWEEP_RATES = [1e-3, 2e-3, 4e-3]
SWEEP_LAYERS = 4
SWEEP_SEED = 100
SEEDS_BY_LAYERS = {4: [0, 1, 2], 5: [0, 1, 2], 6: [0, 1]}


def train_if_missing(config: TrainingConfig) -> dict[str, Any]:
    """Return the saved result, training only when there is none."""
    path = RUNS / config.name / "result.json"
    return read_json(path) if path.exists() else train(config)


def sweep_score(rate: float) -> float:
    """Return the dev-A score of one learning rate."""
    name = f"lr_L{SWEEP_LAYERS}_{rate:g}"
    config = TrainingConfig(name, SWEEP_LAYERS, SWEEP_SEED, rate, no_dump=True)
    return float(train_if_missing(config)["devA_bpc"])


def choose_learning_rate() -> float:
    """Run the sweep, save it, and return the best rate."""
    scores = {rate: sweep_score(rate) for rate in SWEEP_RATES}
    best = min(scores, key=lambda rate: scores[rate])
    if best == SWEEP_RATES[0]:
        scores[best / 2] = sweep_score(best / 2)
    elif best == SWEEP_RATES[-1]:
        scores[best * 2] = sweep_score(best * 2)
    best = min(scores, key=lambda rate: scores[rate])
    table = {str(rate): bits for rate, bits in sorted(scores.items())}
    content = {"sweep_devA_bpc": table, "chosen_lr": best}
    write_json(SESSION_0_RESULTS / "lr_sweep.json", content)
    return best


def main() -> None:
    """Run the whole session, skipping runs that are already saved."""
    rate = choose_learning_rate()
    for layers, seeds in SEEDS_BY_LAYERS.items():
        for seed in seeds:
            train_if_missing(TrainingConfig(f"B{layers}_s{seed}", layers, seed, rate))
