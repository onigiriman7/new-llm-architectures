"""Exploratory: how much does each of P, I and D give version 4?

Each group of the memory's signal is replaced, in turn, by its average over the texts: the model
still runs, but can no longer tell one moment from another through that group. The cost in bits
is what the group was worth. Also P, I and D removed together. The memory itself runs as usual
(it never reads the signal), so only what intuition hears and what attention is asked change.
Same 128 dev-A texts as the behaviour tests. No limits were set: this reading is exploratory.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from planspell.thought_blocks_four import GROUPS, StateFour, ThoughtBlocksFour, ThoughtConfigFour
from sessions.four_blocks.small_run import THREADS
from sessions.thoughts.behaviours import LENGTH, RESULTS, TEXTS
from sessions.thoughts.behaviours_four import load_four, watch
from sessions.thoughts.plan_probe import spot_in_word
from sessions.thoughts.probes import dev_pieces
from sessions.thoughts.train_four import BIG_NAME, CONFIGS, NAME

NAMES = ("P", "I", "D")


class Held(ThoughtBlocksFour):
    """Version 4 with some groups of the signal held at their average."""

    held: tuple[int, ...] = ()
    average: torch.Tensor | None = None
    sums: list[torch.Tensor]

    def signal(self, state: StateFour) -> torch.Tensor:
        """Return the signal, with the held groups at their average (and note it if unheld)."""
        found = super().signal(state)
        if self.average is None:
            self.sums.append(found.detach().flatten(0, 1))
            return found
        size = found.shape[-1] // GROUPS
        mask = torch.zeros(found.shape[-1], dtype=torch.bool)
        for group in self.held:
            mask[group * size : (group + 1) * size] = True
        return torch.where(mask, self.average, found)


def summary(model: Held, text: torch.Tensor) -> dict[str, float]:
    """Return bits of the answer and of the feeling, and looks."""
    seen = watch(model, text)
    later = spot_in_word(text[:, 1:]) >= 3
    return {
        "bits": float(seen.bits.mean()),
        "feeling_bits": float(seen.tick_bits[..., 0].mean()),
        "feeling_bits_later_letters": float(seen.tick_bits[..., 0][later].mean()),
        "looks": float(seen.looks.mean()),
    }


def main(run: str = NAME, out: str = "pid_value.json") -> None:
    """Hold each group, then all three, and save what it costs."""
    torch.set_num_threads(THREADS)
    model = Held(CONFIGS[run])
    model.load_state_dict(load_four(run).state_dict())
    model.eval()
    model.sums = []
    text = dev_pieces(TEXTS, LENGTH, 11)
    report: dict[str, Any] = {"normal": summary(model, text)}
    model.average = torch.cat(model.sums).mean(0)
    trials = [((k,), f"without_{name}") for k, name in enumerate(NAMES)]
    for held, name in [*trials, ((0, 1, 2), "without_P_I_D")]:
        model.held = held
        found = summary(model, text)
        found["cost"] = found["bits"] - report["normal"]["bits"]
        found["feeling_cost"] = found["feeling_bits"] - report["normal"]["feeling_bits"]
        report[name] = found
        print(name, json.dumps(found), flush=True)
    (RESULTS / out).write_text(json.dumps(report, indent=1))


def main_big() -> None:
    """Measure the long run of version 4."""
    main(BIG_NAME, "pid_value_big.json")
