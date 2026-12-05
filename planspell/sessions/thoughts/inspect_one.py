"""Exploratory look inside version 1 after training, to learn from it before version 2.

Not a test: no limits were set. Questions: do the thoughts differ from each other, how often could
one speak, how much could the best of them save, and how much does the one on stage save?
"""

from __future__ import annotations

import json

import torch

from planspell.paths import PROJECT
from sessions.thoughts.probes import dev_pieces, load_thoughts, together, watch

TEXTS = 128
LENGTH = 257
SEED = 7  # not one of the behaviour tests' seeds


def correlations(values: torch.Tensor) -> list[list[float]]:
    """Return how alike the thoughts' columns are, over all letters."""
    flat = values.reshape(-1, values.shape[-1]).T
    return [[round(float(x), 3) for x in row] for row in torch.corrcoef(flat)]


def main() -> None:
    """Watch the model read dev texts, and write what was found."""
    torch.manual_seed(SEED)
    model = load_thoughts()
    record = watch(model, dev_pieces(TEXTS, LENGTH, SEED))
    alone = record.each_bits[..., 0]
    saving = alone[..., None] - record.each_bits[..., 1:]
    strength = record.energy - record.tired
    on = record.stage > 0
    found = {
        "bits_said": float(record.bits.mean()),
        "bits_alone": float(alone.mean()),
        "stage_share": [float((record.stage == k).float().mean()) for k in range(5)],
        "saving_each_mean": saving.mean((0, 1)).tolist(),
        "saving_each_share_positive": (saving > 0).float().mean((0, 1)).tolist(),
        "saving_best_of_four": float(saving.max(-1).values.clamp(min=0).mean()),
        "saving_on_stage": float((alone - record.bits)[on].mean()) if on.any() else None,
        "saving_correlation": correlations(saving),
        "dopamine_mean": record.dopamine.mean((0, 1)).tolist(),
        "strength_above_0": float((strength.max(-1).values > 0).float().mean()),
        "strength_above_hold": float((strength.max(-1).values > 0.5).float().mean()),
        "strength_mean": strength.mean((0, 1)).tolist(),
        "energy_predicts_saving": [together(strength[..., k], saving[..., k]) for k in range(4)],
        "saving_follows_last": [
            together(saving[:, :-1, k], saving[:, 1:, k]) for k in range(4)
        ],
        "ticks_mean": float(record.ticks.float().mean()),
        "ticks_all_three": float((record.ticks == 3).float().mean()),
    }
    out = PROJECT / "sessions" / "thoughts" / "results" / "inspect_one.json"
    out.write_text(json.dumps(found, indent=1))
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
