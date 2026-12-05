"""Run any part of the project: `python -I run.py <command>`. Use `help` for the list."""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
COMMANDS = {
    "check": ("tools.check_all", "check the coding rules and run every test"),
    "session0-train": ("sessions.session_0_depth.train_baselines", "train missing baselines"),
    "session0-analyze": ("sessions.session_0_depth.analyze", "rewrite the session 0 numbers"),
    "session1-trigger": ("sessions.session_1_trigger.trigger_check", "rewrite the trigger check"),
    "session2-build": ("sessions.session_2_build.build_checks", "reach, speed and compute checks"),
    "session2.5-reference": ("sessions.session_2_5_design.reference", "train the reference run"),
    "session2.5-variants": ("sessions.session_2_5_design.variants", "train the small variants"),
    "session2.5-sweeps": ("sessions.session_2_5_design.sweeps", "evaluation-only sweeps"),
    "session2.5-memory": ("sessions.session_2_5_design.memory_refit", "rank awareness signals"),
    "four-blocks": ("sessions.four_blocks.small_run", "small run of the four-block model"),
    "four-blocks-look": ("sessions.four_blocks.look_inside", "look inside the trained small model"),
    "four-blocks-ticks": ("sessions.four_blocks.tick_disagreement", "are the ticks gambling?"),
    "four-blocks-answer-only": ("sessions.four_blocks.answer_only_run", "loss diagnostic"),
    "four-blocks-fresh": ("sessions.four_blocks.fresh_runs", "memory off: pick or blend"),
    "four-blocks-compare": ("sessions.four_blocks.compare_runs", "compare the four-block runs"),
    "four-blocks-answer-pick": (
        "sessions.four_blocks.fresh_answer_only_run",
        "one run: answer only, no memory, pick",
    ),
    "four-blocks-trace": ("sessions.four_blocks.trace_run", "record every block on real text"),
    "four-blocks-text-use": ("sessions.four_blocks.trace_context", "how much text each model uses"),
    "four-blocks-long": ("sessions.four_blocks.long_runs", "longer runs: plain, memory off, on"),
    "four-blocks-habit-trial": ("sessions.four_blocks.habit_trial", "can intuition alone read?"),
    "four-blocks-habit-first": ("sessions.four_blocks.habit_first_runs", "habits first, in cycles"),
    "four-blocks-focus-trace": ("sessions.four_blocks.focus_trace", "why reason did not learn"),
    "thoughts-train": ("sessions.thoughts.train_thoughts", "train the competing thoughts"),
    "thoughts-behaviours": ("sessions.thoughts.behaviours", "test six behaviours"),
    "thoughts-inspect-one": ("sessions.thoughts.inspect_one", "look inside version 1"),
    "thoughts-train-two": ("sessions.thoughts.train_two", "train version 2"),
    "thoughts-behaviours-two": ("sessions.thoughts.behaviours_two", "test version 2"),
    "thoughts-plan-probe": ("sessions.thoughts.plan_probe", "look for word plans in version 2"),
    "thoughts-plan-readout": ("sessions.thoughts.plan_readout", "redo the plan read-out"),
    "thoughts-train-three": ("sessions.thoughts.train_three", "train version 3"),
    "thoughts-behaviours-three": ("sessions.thoughts.behaviours_three", "test version 3"),
    "thoughts-train-four": ("sessions.thoughts.train_four", "train version 4"),
    "thoughts-behaviours-four": ("sessions.thoughts.behaviours_four", "test version 4"),
    "thoughts-pid-value": ("sessions.thoughts.pid_value", "what P, I and D each give"),
    "thoughts-train-four-big": ("sessions.thoughts.train_four:main_big", "long run of version 4"),
    "thoughts-behaviours-four-big": ("sessions.thoughts.behaviours_four:main_big", "test it"),
    "thoughts-pid-value-big": ("sessions.thoughts.pid_value:main_big", "P, I and D in it"),
    "thoughts-long-text": ("sessions.thoughts.long_text", "version 4 on long texts"),
    "thoughts-train-five": ("sessions.thoughts.train_five", "train version 5 (feel, look if lost)"),
    "thoughts-plain-record": ("sessions.thoughts.plain_record", "train its plain opponent"),
    "thoughts-behaviours-five": ("sessions.thoughts.behaviours_five", "test version 5"),
    "thoughts-d-foresight": ("sessions.thoughts.d_foresight", "does D warn of surprise"),
    "thoughts-d-controls": ("sessions.thoughts.d_foresight_controls", "is D only the letter"),
    "thoughts-pid-foresight": ("sessions.thoughts.pid_foresight", "D against P, I, memory"),
    "report-figures": ("sessions.thoughts.report_figures", "draw the report's charts"),
    "report-diagrams": ("sessions.thoughts.report_diagrams", "draw diagrams and the GIF"),
    "session1-followup": ("sessions.session_1_trigger.position_followup", "rewrite the follow-up"),
}


def main() -> None:
    """Run the command named on the command line."""
    sys.path[:0] = [str(PROJECT / "src"), str(PROJECT)]
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    name = sys.argv[1] if len(sys.argv) == 2 else "help"
    if name not in COMMANDS:
        for command, (_, meaning) in COMMANDS.items():
            print(f"{command:20s} {meaning}")
        raise SystemExit(0 if name == "help" else 2)
    module, _, function = COMMANDS[name][0].partition(":")
    getattr(importlib.import_module(module), function or "main")()


if __name__ == "__main__":
    main()
