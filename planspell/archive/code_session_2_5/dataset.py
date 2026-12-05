"""enwik8 and its splits. The test split cannot be loaded from here."""

from __future__ import annotations

import numpy as np

from planspell.paths import ENWIK8

TOTAL_BYTES = 100_000_000
TRAIN_BYTES = 90_000_000
VALIDATION_BYTES = 5_000_000
DEV_B_START = 2_500_000  # dev-A is validation[:DEV_B_START], dev-B is the rest
CONTEXT = 512


def load_split(name: str) -> np.ndarray:
    """Return the "train" or "val" bytes as a read-only array."""
    data = np.memmap(ENWIK8, dtype=np.uint8, mode="r")
    if len(data) != TOTAL_BYTES:
        raise ValueError(f"enwik8 must be {TOTAL_BYTES} bytes, found {len(data)}")
    if name == "train":
        return data[:TRAIN_BYTES]
    if name == "val":
        return data[TRAIN_BYTES : TRAIN_BYTES + VALIDATION_BYTES]
    raise ValueError(f"unknown split {name!r}: only 'train' and 'val' are available")
