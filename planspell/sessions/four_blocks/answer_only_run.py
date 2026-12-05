"""EXPLORATORY diagnostic: the same small run with one term of the loss removed (the best tick)."""

from __future__ import annotations

import torch

from planspell.four_blocks_loss import answer_only_loss
from sessions.four_blocks.small_run import THREADS, train_four_blocks


def main() -> None:
    """Train it as runs/F_answer_only, leaving the first run alone."""
    torch.set_num_threads(THREADS)
    train_four_blocks("F_answer_only", answer_only_loss)
