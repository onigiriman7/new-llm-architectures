"""The charts of the report, drawn from the saved logs and results into docs/figures/.

Nothing is trained or measured here; every number comes from a file written by an earlier script.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be chosen first)

from planspell.paths import RUNS  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE.parent.parent / "docs" / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RUN_NAMES = {"T_thoughts_four_big": ("Version 1", ORANGE), "T_thoughts_five": ("Version 2", BLUE),
             "L_plain_192": ("Plain transformer, same 192-letter window", AQUA)}


def styled(width: float = 7.0, height: float = 3.6) -> tuple[Any, Any]:
    """Return a figure and axes with recessive grid and axes."""
    figure, axes = plt.subplots(figsize=(width, height), dpi=200)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(SOFT)
    axes.tick_params(colors=SOFT, labelsize=8)
    return figure, axes


def saved(figure: Any, name: str) -> None:
    """Save a figure as a PNG in docs/figures/, and close it."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(FIGURES / f"{name}.png", facecolor="white")
    plt.close(figure)


def dev_curve(name: str) -> tuple[list[int], list[float]]:
    """Return the steps and dev bits a run logged."""
    steps, bits = [], []
    for line in (RUNS / name / "log.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "dev_bits" in record:
            steps.append(record["step"])
            bits.append(record["dev_bits"])
    return steps, bits


def training_curves() -> None:
    """Dev bits over training: version 1, version 2 and the plain transformer."""
    figure, axes = styled()
    for name, (label, colour) in RUN_NAMES.items():
        steps, bits = dev_curve(name)
        axes.plot(steps, bits, color=colour, linewidth=2)
        axes.annotate(f"{label}: {bits[-1]:.2f}", (steps[-1], bits[-1]), xytext=(6, 0),
                      textcoords="offset points", va="center", fontsize=8, color=INK)
    axes.set_ylim(1.5, 5.3)
    axes.set_xlim(0, 33000)
    axes.set_xlabel("training step", fontsize=8, color=SOFT)
    axes.set_ylabel("dev bits per letter (lower is better)", fontsize=8, color=SOFT)
    saved(figure, "training_curves")


def looks_over_training() -> None:
    """Version 2: the share of letters that look back, and the line of surprise, over training."""
    figure, axes = styled(7.0, 3.0)
    steps, share = [], []
    for line in (RUNS / "T_thoughts_five" / "log.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "dev_look_share" in record:
            steps.append(record["step"])
            share.append(100 * record["dev_look_share"])
    axes.plot(steps, share, color=BLUE, linewidth=2)
    marks = ((3000, "memory starts\nlearning", "right"), (6000, "line starts\nrising", "left"),
             (15000, "line reaches\n3 bits", "left"))
    for step, text, side in marks:
        axes.axvline(step, color=SOFT, linewidth=0.8, linestyle=":")
        axes.text(step + (200 if side == "left" else -200), 18, text, fontsize=7, color=SOFT,
                  va="top", ha=side)
    axes.set_ylim(0, 75)
    axes.set_xlabel("training step", fontsize=8, color=SOFT)
    axes.set_ylabel("% of letters that look back", fontsize=8, color=SOFT)
    saved(figure, "looks_over_training")


def long_text() -> None:
    """Bits by stretches of 512 letters on long texts: the trance, its fix, and version 2."""
    old = json.loads((RESULTS / "long_text.json").read_text())
    five = json.loads((RESULTS / "behaviours_five.json").read_text())
    lines = (("Version 1, first run (the trance)", old["T_thoughts_four"]["carried"], ORANGE, 0),
             ("Version 1, long run (every letter looks)", old["T_thoughts_four_big"]["carried"],
              ORANGE, -7),
             ("Version 2", {"bits_by_512": five["no_trance"]["bits_by_512"]}, BLUE, 7))
    figure, axes = styled()
    for label, found, colour, shift in lines:
        bits = found["bits_by_512"]
        starts = [512 * (k + 1) for k in range(len(bits))]
        axes.plot(starts, bits, color=colour, linewidth=2, linestyle="--" if shift == 0 else "-",
                  marker="o", markersize=4)
        axes.annotate(label, (starts[-1], bits[-1]), xytext=(6, shift), textcoords="offset points",
                      va="center", fontsize=8, color=INK)
    axes.set_xlim(0, 7400)
    axes.set_ylim(0, 7)
    axes.set_xlabel("letters read with one carried memory", fontsize=8, color=SOFT)
    axes.set_ylabel("bits per letter", fontsize=8, color=SOFT)
    saved(figure, "long_text")


def looks_by_place() -> None:
    """Version 2: how often it looks back, by where the letter it just read sits in its word."""
    five = json.loads((RESULTS / "behaviours_five.json").read_text())
    rates = five["where_it_looks"]["look_rate"]
    names = (("between words", "between_words"), ("1st letter of a word", "spot_0"),
             ("2nd letter", "spot_1"), ("3rd letter on", "later"))
    figure, axes = styled(6.0, 3.0)
    values = [100 * rates[key] for _, key in names]
    axes.bar(range(len(names)), values, color=BLUE, width=0.6)
    for place, value in enumerate(values):
        axes.text(place, value + 1.5, f"{value:.0f}%", ha="center", fontsize=8, color=INK)
    axes.set_xticks(range(len(names)), [label for label, _ in names])
    axes.set_ylim(0, 90)
    axes.set_ylabel("% that look back", fontsize=8, color=SOFT)
    saved(figure, "looks_by_place")


def foresight() -> None:
    """How much each part of the memory adds to warning of trouble two letters ahead."""
    gains = json.loads((RESULTS / "pid_foresight.json").read_text())["ahead_2"]["gain"]
    names = (("P", "P"), ("I", "I"), ("D", "D"), ("P, I and D", "PID"), ("raw neurons", "neurons"))
    figure, axes = styled(6.0, 3.0)
    values = [gains[key] for _, key in names]
    colours = [BLUE, BLUE, ORANGE, BLUE, SOFT]
    axes.bar(range(len(names)), values, color=colours, width=0.6)
    for place, value in enumerate(values):
        axes.text(place, value + 0.002, f"+{value:.3f}", ha="center", fontsize=8, color=INK)
    axes.set_xticks(range(len(names)), [label for label, _ in names])
    axes.set_ylim(0, 0.085)
    axes.set_ylabel("added area under the curve", fontsize=8, color=SOFT)
    saved(figure, "foresight")


def main() -> None:
    """Draw every chart."""
    training_curves()
    looks_over_training()
    long_text()
    looks_by_place()
    foresight()
