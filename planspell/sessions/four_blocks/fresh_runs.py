"""Memory off, with awareness picking outright or blending; two seeds each, same data as before.

Exploratory. The memory-on run (F_small, seed 0, blending) is the comparison, trained before.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from planspell.four_blocks_loss import training_loss
from planspell.paths import RUNS
from planspell.run_files import write_json
from sessions.four_blocks.small_run import CONFIG, RESULTS, THREADS, train_four_blocks, train_plain

SEEDS = [0, 1]
VARIANTS = {
    "pick": replace(CONFIG, memory=False, pick=True),
    "blend": replace(CONFIG, memory=False, pick=False),
}


def main() -> None:
    """Train every missing run and record the plain model for each seed."""
    torch.set_num_threads(THREADS)
    plain = {str(seed): train_plain(seed) for seed in SEEDS}
    write_json(RESULTS / "plain_by_seed.json", plain)
    print("plain", plain, flush=True)
    for seed in SEEDS:
        for name, config in VARIANTS.items():
            label = f"F_fresh_{name}_s{seed}"
            if not (RUNS / label / "model.pt").exists():
                print(label, flush=True)
                train_four_blocks(label, training_loss, config, seed)
