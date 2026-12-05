"""EXPLORATORY: compare the memory-on run with the memory-off runs. No training. Scored on dev-A."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from planspell.paths import RUNS
from planspell.run_files import read_json, write_json
from sessions.four_blocks.fresh_runs import SEEDS, VARIANTS
from sessions.four_blocks.look_inside import BATCH, Probe, Switches, row, score
from sessions.four_blocks.small_run import CONFIG, RESULTS, THREADS, dev_windows
from sessions.four_blocks.tick_disagreement import collect, report_ticks


def runs() -> dict[str, Any]:
    """Return every run and the settings it was trained with."""
    table = {"F_small": CONFIG}
    for name, config in VARIANTS.items():
        for seed in SEEDS:
            table[f"F_fresh_{name}_s{seed}"] = config
    table["F_fresh_pick_answer_only_s0"] = VARIANTS["pick"]
    return table


def load(name: str, config: Any) -> Probe:
    """Load one run with its own settings."""
    model = Probe(config)
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location="cpu"))
    return model


@torch.no_grad()
def choices(model: Probe, windows: torch.Tensor) -> list[float]:
    """Return, for every tick, how often awareness chose thinking over looking."""
    think = []
    for first in range(0, len(windows), BATCH):
        letters = model(windows[first : first + BATCH])
        think.append(torch.stack([letter.think for letter in letters], 2))
    return [float(value) for value in torch.cat(think, 1).mean(dim=(1, 2))]


def look(model: Probe, windows: torch.Tensor) -> dict[str, Any]:
    """Return the numbers for one run."""
    config = model.config
    report: dict[str, Any] = {"normal": row(score(model, windows))}
    report["thinking_share"] = choices(model, windows)
    report["most_ticks_allowed"] = {}
    for ticks in range(1, config.ticks + 1):
        model.config = replace(config, ticks=ticks)
        report["most_ticks_allowed"][str(ticks)] = row(score(model, windows))["bits"]
    model.config = config
    for label, switches in {
        "push_off": Switches(push=False),
        "change_off": Switches(change=False),
        "awareness_off": Switches(push=False, change=False),
    }.items():
        model.switches = switches
        report[label] = row(score(model, windows))["bits"]
    model.switches = Switches()
    model.config = replace(config, threshold=2.0)
    report["ticks_compared"] = report_ticks(*collect(model, windows))
    return report


def main() -> None:
    """Compare every finished run."""
    torch.set_num_threads(THREADS)
    windows = dev_windows()
    table = {}
    for name, config in runs().items():
        if (RUNS / name / "model.pt").exists():
            table[name] = look(load(name, config), windows)
            print(name, table[name]["normal"], table[name]["thinking_share"], flush=True)
    plain = read_json(RESULTS / "plain_by_seed.json")
    write_json(RESULTS / "compare_runs.json", {"plain": plain, "runs": table})
