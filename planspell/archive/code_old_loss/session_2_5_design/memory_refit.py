"""Session 2.5a: which kinds of information does awareness need? Fitted on dev-A, scored on dev-A.

Random choices are made in a finished model, so the bits each choice saved are known without bias.
A small network predicts them from different groups of features. The score is R squared on windows
not used for fitting. Features and gains come from one model, so this ranks information, not models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from planspell.awareness import Policy, feature_groups
from planspell.dataset import load_split
from planspell.model_config import ATTEND, REASON
from planspell.paths import PROJECT
from planspell.planspell_evaluation import windows_of
from planspell.planspell_losses import attend_gain, reason_gain
from planspell.planspell_model import PlanSpell
from planspell.run_files import write_json
from planspell.training import pick_device
from sessions.session_2_5_design.sweeps import load_run

WINDOWS, BATCH, KEEP, FIT_STEPS = 320, 16, 0.25, 400
GROUPS = {
    "everything": (
        "signals",
        "activity",
        "position",
        "short_signals",
        "short_activity",
        "long_memory",
    ),
    "no_memory": ("signals", "activity", "position"),
    "no_long_memory": ("signals", "activity", "position", "short_signals", "short_activity"),
    "no_position": ("signals", "activity", "short_signals", "short_activity", "long_memory"),
    "signals_only": ("signals",),
    "signals_and_position": ("signals", "position"),
    "surprise_and_uncertainty": ("two",),
}
RESULTS = PROJECT / "sessions" / "session_2_5_design" / "results"


@torch.no_grad()
def collect(model: PlanSpell, windows: np.ndarray) -> dict[str, list[torch.Tensor]]:
    """Return features and bits saved for randomly made choices."""
    found: dict[str, list[torch.Tensor]] = {"attend": [], "reason": []}
    for first in range(0, len(windows), BATCH):
        text = torch.from_numpy(windows[first : first + BATCH]).to(pick_device())
        output = model(text, Policy((0.4, 0.3, 0.3)))
        plan_gain = reason_gain(output)
        for tick, record in enumerate(output.ticks):
            for name, kind in (("attend", ATTEND), ("reason", REASON)):
                gain = attend_gain(output, tick) if kind == ATTEND else plan_gain
                chosen = (record.action == kind) & (torch.rand_like(gain) < KEEP)
                chosen[:, -1] = False
                row = torch.cat([record.features[chosen], gain[chosen][:, None]], dim=1)
                rows = torch.full((len(row), 1), float(first // BATCH), device=row.device)
                found[name].append(torch.cat([row, rows], dim=1).cpu())
    return found


def columns_of(names: tuple[str, ...], groups: dict[str, slice]) -> list[int]:
    """Return the feature columns of some groups; "two" means surprise and uncertainty."""
    if names == ("two",):
        return [0, 1]
    return [column for name in names for column in range(groups[name].start, groups[name].stop)]


def fit_score(rows: torch.Tensor, columns: list[int]) -> float:
    """Fit on the first three quarters of the batches and return R squared on the rest."""
    batch = rows[:, -1]
    fit = batch < 0.75 * batch.max()
    wanted = rows[:, -2].clamp(-5, 5)
    inputs = rows[:, columns]
    centre, spread = inputs[fit].mean(0), inputs[fit].std(0).clamp(min=1e-4)
    inputs = (inputs - centre) / spread
    torch.manual_seed(0)
    network = nn.Sequential(nn.Linear(len(columns), 64), nn.GELU(), nn.Linear(64, 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=2e-3)
    for _ in range(FIT_STEPS):
        pick = torch.randint(0, int(fit.sum()), (4096,))
        predicted = network(inputs[fit][pick]).squeeze(-1)
        loss = nn.functional.huber_loss(predicted, wanted[fit][pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        error = (network(inputs[~fit]).squeeze(-1) - wanted[~fit]).pow(2).mean()
    return float(1 - error / wanted[~fit].var())


def main() -> None:
    """Rank the feature groups of the reference run."""
    model = load_run("P_reference")
    windows = windows_of(load_split("val"), 0, WINDOWS)
    groups = feature_groups(model.config)
    report: dict[str, Any] = {}
    for name, pieces in collect(model, windows).items():
        rows = torch.cat(pieces)
        scores = {label: fit_score(rows, columns_of(g, groups)) for label, g in GROUPS.items()}
        gains = rows[:, -2]
        mean = float(gains.mean())
        report[name] = {"rows": len(rows), "mean_gain_bits": mean, "r_squared": scores}
        print(name, report[name])
    write_json(RESULTS / "memory_refit.json", report)
