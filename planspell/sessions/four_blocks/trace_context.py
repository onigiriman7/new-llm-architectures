"""EXPLORATORY: how much of the text does each model use? One plain reference is retrained.

Letters further back than k are replaced by other text, and the cost of the last letter is measured.
The plain model repeats train_plain of small_run (same seed and bytes) and must give its bits again.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from planspell.dataset import load_split
from planspell.four_blocks import FourBlocks
from planspell.four_blocks_loss import letter_costs
from planspell.plain_model import PlainTransformer
from planspell.run_files import write_json
from sessions.four_blocks.small_run import (
    CONFIG,
    LOG_EVERY,
    PLAIN_LAYERS,
    RATE,
    RESULTS,
    STEPS,
    THREADS,
    dev_windows,
    rate_at,
    sample,
)
from sessions.four_blocks.trace_parts import load_recorder
from sessions.four_blocks.trace_run import (
    NAME,
    PROBE_WINDOWS,
    letter_counts,
    read_out,
    train_windows,
)

KEPT = [1, 2, 3, 4, 8, 16, 32, 63]
PLACES = 4096
COUNTED_WINDOWS = 35200  # the number of windows the models trained on


def plain_model() -> tuple[PlainTransformer, list[dict[str, float]]]:
    """Train the plain reference and keep its training curve."""
    torch.manual_seed(0)
    model = PlainTransformer(PLAIN_LAYERS, CONFIG.context)
    rng, text = np.random.default_rng(0), load_split("train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01)
    curve = []
    for step in range(STEPS):
        batch = sample(text, rng)
        optimizer.param_groups[0]["lr"] = rate_at(step)
        logits = model(batch)[:, :-1].reshape(-1, 256)
        loss = functional.cross_entropy(logits, batch[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % LOG_EVERY == 0:
            curve.append({"step": step, "bits": float(loss.detach()) / math.log(2)})
    return model, curve


def plain_bits(model: PlainTransformer, text: torch.Tensor) -> torch.Tensor:
    """Return the cost of every letter after the first."""
    logits = model(text)[:, :-1]
    target = text[:, 1:]
    costs = functional.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    return costs / math.log(2)


def four_bits(model: FourBlocks, text: torch.Tensor) -> torch.Tensor:
    """Return the emitted cost of every letter after the first."""
    return letter_costs(model(text), text).answer


def use_of_text(bits_of: Callable[[torch.Tensor], torch.Tensor]) -> dict[str, float]:
    """Return the cost of the last letter when only the nearest k letters are real."""
    text, rng = load_split("val"), np.random.default_rng(7)
    starts = rng.integers(0, len(text) - CONFIG.context, size=2 * PLACES)
    rows = np.stack([np.asarray(text[i : i + CONFIG.context]) for i in starts])
    real, other = torch.from_numpy(rows.astype(np.int64)).chunk(2)
    result = {}
    for kept in KEPT:
        mixed = real.clone()
        edge = CONFIG.context - 1 - kept  # real letters are edge .. context-2; the last is the goal
        mixed[:, :edge] = other[:, :edge]
        with torch.no_grad():
            costs = torch.cat([bits_of(part)[:, -1] for part in mixed.split(64)])
        result[str(kept)] = float(costs.mean())
    return result


@torch.no_grad()
def plain_states(model: PlainTransformer, windows: torch.Tensor) -> torch.Tensor:
    """Return the letter states after three layers of the plain model."""
    kept = []
    for text in windows.split(64):
        state = model.tok(text) + model.pos(torch.arange(text.shape[1]))
        for block in model.blocks[: CONFIG.layers]:
            state = block(state)
        kept.append(state[:, :-1].flatten(0, 1))
    return torch.cat(kept)


def counted_windows() -> torch.Tensor:
    """Return as much train text as a model saw."""
    text, rng = load_split("train"), np.random.default_rng(99)
    starts = rng.integers(0, len(text) - CONFIG.context, size=COUNTED_WINDOWS)
    rows = np.stack([np.asarray(text[i : i + CONFIG.context]) for i in starts])
    return torch.from_numpy(rows.astype(np.int64))


def main() -> None:
    """Measure and save."""
    torch.set_num_threads(THREADS)
    dev, train = dev_windows(), train_windows()[:PROBE_WINDOWS]
    four = load_recorder(NAME)
    plain, curve = plain_model()
    with torch.no_grad():
        score = float(plain_bits(plain, dev).mean())
    print("plain", round(score, 4), flush=True)
    result: dict[str, Any] = {
        "plain_dev_bits": score,
        "plain_curve": curve,
        "counting": letter_counts(counted_windows(), dev),
        "text_kept_plain": use_of_text(lambda t: plain_bits(plain, t)),
        "text_kept_four_blocks": use_of_text(lambda t: four_bits(four, t)),
        "plain_read_out_after_3_layers": read_out(
            plain_states(plain, train), train[:, 1:].flatten(),
            plain_states(plain, dev), dev[:, 1:].flatten(),
        ),
    }
    write_json(RESULTS / "trace_context.json", result)
    print({k: v for k, v in result.items() if k != "plain_curve"})
