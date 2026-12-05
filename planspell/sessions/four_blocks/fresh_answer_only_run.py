"""One run: the answer-only loss, no memory across letters, and awareness picking outright."""

from __future__ import annotations

import torch

from planspell.four_blocks_loss import answer_only_loss
from sessions.four_blocks.fresh_runs import VARIANTS
from sessions.four_blocks.small_run import THREADS, train_four_blocks

NAME = "F_fresh_pick_answer_only_s0"


def main() -> None:
    """Train it with seed 0."""
    torch.set_num_threads(THREADS)
    train_four_blocks(NAME, answer_only_loss, VARIANTS["pick"], 0)
