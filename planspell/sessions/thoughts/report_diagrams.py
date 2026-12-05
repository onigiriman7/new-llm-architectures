"""The architecture diagrams of the report, and a GIF of version 2 reading, into docs/figures/.

The GIF runs the trained version 2 (through the readable `feeling.py`) on one stretch of dev text:
each letter is coloured by how it was written, from memory alone or after looking back.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from matplotlib import animation
from matplotlib import patches

from planspell.dataset import load_split
from planspell.feeling import from_trained
from planspell.paths import RUNS
from sessions.thoughts.report_figures import BLUE, FIGURES, INK, ORANGE, SOFT, plt, saved

MEMORY_FILL, RECORD_FILL, PLAIN_FILL = "#dbe8f8", "#fbe1d6", "#f2f1ee"
GIF_START, WARM, SHOWN, PER_LINE = 3_000_000, 300, 160, 40  # where in dev, and how much


def box(axes: Any, place: tuple[float, float, float, float], text: str, fill: str) -> None:
    """Draw a rounded box with centred text; place is left, bottom, width, height."""
    left, bottom, width, height = place
    axes.add_patch(patches.FancyBboxPatch((left, bottom), width, height,
                                          boxstyle="round,pad=0.02,rounding_size=0.12",
                                          facecolor=fill, edgecolor=SOFT, linewidth=1))
    axes.text(left + width / 2, bottom + height / 2, text, ha="center", va="center",
              fontsize=8, color=INK, wrap=True)


def arrow(axes: Any, start: tuple[float, float], end: tuple[float, float], text: str = "",
          dashed: bool = False) -> None:
    """Draw an arrow, with an optional label at its middle."""
    axes.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": SOFT, "lw": 1.2,
                                              "linestyle": "--" if dashed else "-"})
    if text:
        middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        axes.text(middle[0] + 0.08, middle[1], text, fontsize=7, color=SOFT, va="center")


def note(axes: Any, place: tuple[float, float], text: str) -> None:
    """Write a small label at a place."""
    axes.text(place[0], place[1], text, fontsize=7, color=SOFT, va="center")


def canvas() -> tuple[Any, Any]:
    """Return an empty 10 by 6 drawing area."""
    figure, axes = plt.subplots(figsize=(8.5, 5.1), dpi=200)
    axes.set_xlim(0, 10)
    axes.set_ylim(0, 6)
    axes.axis("off")
    return figure, axes


def version_two() -> None:
    """Version 2: the memory hears only news; the record is read only after a surprise."""
    figure, axes = canvas()
    box(axes, (0.2, 4.8, 2.2, 0.9), "letter arrives", PLAIN_FILL)
    box(axes, (3.0, 4.8, 2.9, 0.9), "surprise\n= bits the last answer paid for it", PLAIN_FILL)
    box(axes, (6.5, 4.8, 3.3, 0.9), "news\n= the letter − what was expected", PLAIN_FILL)
    box(axes, (3.0, 2.5, 4.0, 1.6), "MEMORY (dynamic, fixed size)\n96 neurons, each with its own "
        "network\nover its last 4 inputs; read as P, I, D\n(how neuron pairs move together)",
        MEMORY_FILL)
    box(axes, (7.6, 2.8, 2.2, 1.0), "intuition\n→ the feeling", PLAIN_FILL)
    box(axes, (0.2, 0.3, 4.4, 1.2), "RECORD (static)\nattention over the last 192 letters,\n"
        "exactly as written", RECORD_FILL)
    box(axes, (5.6, 0.3, 4.2, 1.2), "answer\nsurprise ≤ 3 bits: write the feeling\n"
        "surprise > 3 bits: write again with what was found", PLAIN_FILL)
    arrow(axes, (2.4, 5.25), (3.0, 5.25))
    arrow(axes, (5.9, 5.25), (6.5, 5.25))
    arrow(axes, (8.1, 4.8), (6.2, 4.1), "moves the memory")
    arrow(axes, (7.0, 3.3), (7.6, 3.3))
    arrow(axes, (8.7, 2.8), (8.7, 1.5))
    arrow(axes, (3.6, 2.5), (3.2, 1.5), "", True)
    arrow(axes, (1.2, 1.5), (3.0, 2.9), "", True)
    note(axes, (3.55, 1.95), "only if surprise > 3 bits:\nthe memory asks the record")
    note(axes, (0.2, 2.45), "what was found\nmoves the memory again")
    saved(figure, "architecture_version_2")


def version_one() -> None:
    """Version 1: a blind feeling first, then up to three looks every letter until sure."""
    figure, axes = canvas()
    box(axes, (0.2, 4.8, 2.2, 0.9), "letter arrives", PLAIN_FILL)
    box(axes, (3.0, 2.5, 4.0, 1.6), "MEMORY\n96 neurons, read as P, I, D;\n"
        "moves only when attention looks", MEMORY_FILL)
    box(axes, (7.6, 4.6, 2.2, 1.1), "tick 0: the feeling\n(guess without\nseeing the text)",
        PLAIN_FILL)
    box(axes, (0.2, 0.3, 4.4, 1.2), "ATTENTION\nover the current block of 32 letters", RECORD_FILL)
    box(axes, (5.6, 0.3, 4.2, 1.2), "ticks 1–3: look, move, guess again\nstop once sure ≥ 0.9\n"
        "(every letter looks at least once)", PLAIN_FILL)
    arrow(axes, (1.3, 4.8), (1.3, 1.5), "the letter joins the block")
    arrow(axes, (7.0, 3.6), (7.6, 4.8), "memory alone")
    arrow(axes, (3.6, 2.5), (3.2, 1.5), "", True)
    arrow(axes, (2.0, 1.5), (3.0, 2.7), "", True)
    note(axes, (3.55, 1.95), "the memory asks")
    note(axes, (1.45, 2.45), "found:\nmemory moves")
    arrow(axes, (7.0, 2.9), (7.4, 1.5))
    arrow(axes, (8.7, 1.5), (7.0, 2.6), "next tick", True)
    saved(figure, "architecture_version_1")


@torch.no_grad()
def reading() -> tuple[str, np.ndarray]:
    """Return a stretch of dev text, and whether each of its letters was written after a look."""
    raw = np.asarray(load_split("val")[GIF_START : GIF_START + WARM + SHOWN + 1]).astype(np.int64)
    steps = from_trained(str(RUNS / "T_thoughts_five" / "model.pt"))(torch.from_numpy(raw)[None])
    looked = torch.stack([step.looked[0] for step in steps]).numpy()
    shown = raw[WARM + 1 : WARM + 1 + SHOWN].astype(np.uint8).tobytes()
    text = shown.decode("latin-1").replace("\n", " ")
    return text, looked[WARM : WARM + SHOWN]


def frame(axes: Any, text: str, looked: np.ndarray, shown: int) -> None:
    """Draw the text written so far, each letter coloured by how it was written."""
    axes.clear()
    axes.set_xlim(0, PER_LINE)
    axes.set_ylim(-6.5, 1)
    axes.axis("off")
    for place in range(shown):
        row, column = divmod(place, PER_LINE)
        colour = ORANGE if looked[place] else BLUE
        axes.text(column, -row, text[place], fontsize=11, family="monospace", color=colour,
                  ha="left", va="center")
    axes.text(0, -5.3, "blue: written by feel, from memory alone", fontsize=9, color=BLUE)
    axes.text(0, -6.1, "orange: written after looking back at the record", fontsize=9,
              color=ORANGE)


def reading_gif() -> None:
    """Animate version 2 writing a stretch of dev text."""
    text, looked = reading()
    figure, axes = plt.subplots(figsize=(8.5, 3.2), dpi=100)
    movie = animation.FuncAnimation(figure, lambda shown: frame(axes, text, looked, shown + 1),
                                    frames=len(text), interval=120)
    FIGURES.mkdir(parents=True, exist_ok=True)
    movie.save(FIGURES / "reading.gif", writer=animation.PillowWriter(fps=8))
    frame(axes, text, looked, len(text))
    saved(figure, "reading_last_frame")


def main() -> None:
    """Draw both diagrams and the GIF."""
    version_one()
    version_two()
    reading_gif()
