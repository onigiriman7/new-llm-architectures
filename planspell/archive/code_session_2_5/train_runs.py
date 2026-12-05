"""Train the session 2.5 models: one reference run, then small variants of single settings.

Every run uses seed 0 and the same data. Variants change one setting and use 8M bytes. The reference
uses 20M bytes, and a second short reference (8M) is the fair comparison for the variants.
"""

from __future__ import annotations

from dataclasses import replace

from planspell.model_config import ModelConfig
from planspell.paths import RUNS
from planspell.planspell_losses import LossWeights
from planspell.planspell_training import PlanSpellConfig, train_planspell

SEED = 0
REFERENCE = PlanSpellConfig("P_reference", SEED)
SHORT = replace(REFERENCE, name="P_short", bytes=8_000_000)
VARIANTS = [
    SHORT,
    replace(SHORT, name="P_plan_weight_1", weights=LossWeights(plan=1.0)),
    replace(SHORT, name="P_two_ticks", model=ModelConfig(ticks=2)),
    replace(SHORT, name="P_one_candidate", model=ModelConfig(candidates=1)),
    replace(SHORT, name="P_awareness_weight_1", weights=LossWeights(awareness=1.0)),
]


def train_if_missing(config: PlanSpellConfig) -> None:
    """Train a run unless it has finished before."""
    if not (RUNS / config.name / "result.json").exists():
        train_planspell(config)


def train_reference() -> None:
    """Train the reference run."""
    train_if_missing(REFERENCE)


def train_variants() -> None:
    """Train the short reference and every variant."""
    for config in VARIANTS:
        train_if_missing(config)
