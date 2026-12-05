"""Version 2 of the feeling design (version 5 in these files): look back only when surprised.

Attention is the static record: it sees the text so far, up to `context` letters back. The memory
is the dynamics: its neurons move once every letter, on their own, hearing only news, the part of
the letter that just arrived that was not expected. P, I and D are read from those neurons, so
they follow the error, as a controller's do. Each letter:
1. surprise: the bits the last answer paid for the letter that arrived;
2. news: that letter's embedding minus the embedding the last answer expected; the memory moves;
3. the feeling: intuition guesses the next letter from the memory alone;
4. only if the surprise is above the line, attention looks, asked by the memory; what it found
   moves the memory once more, and intuition writes again with it. Otherwise the feeling is the
   answer.
A fresh memory expects every letter equally (8 bits of surprise), so its first letter looks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn

from planspell.four_blocks import LOG2, Context
from planspell.plain_model import BYTE_VALUES, INIT_STD
from planspell.thought_blocks import keep
from planspell.thought_blocks_four import GROUPS, ThoughtBlocksFour, ThoughtConfigFour


@dataclass(frozen=True)
class ThoughtConfigFive(ThoughtConfigFour):
    """Version 4's memory and sizes, a long record, and the line of surprise."""

    context: int = 192  # letters attention can see at most: the static record
    chunk: int = 64  # letters read at a time; the record keeps what came before them
    surprise_line: float = 3.0  # bits: look back only when the last answer paid more than this
    ahead: int = 4  # letters spelled from memory alone, as if every expectation came true


class StateFive(NamedTuple):
    """What runs on from letter to letter. Sizes: batch, 1, ... and batch, ..."""

    trace: torch.Tensor
    neurons: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    start: torch.Tensor  # the D pairs' synchrony when this letter began
    change: torch.Tensor  # how far the D pairs moved over the last letter
    expected: torch.Tensor  # batch, 256: the last answer, as log probabilities


class StepFive(NamedTuple):
    """What happened at one letter; the guesses are for the letter after it."""

    feeling: torch.Tensor  # batch, 256: from the memory alone
    answer: torch.Tensor  # batch, 256: what was written
    looked: torch.Tensor  # batch
    surprise: torch.Tensor  # batch: bits the last answer paid for this letter
    change: torch.Tensor  # batch, group: D after the letter
    ahead: torch.Tensor | None  # ahead, batch, 256: spelled on from memory alone


class Reading(NamedTuple):
    """How to read: the line of surprise, looks forced on or off, fresh memories, spelling ahead."""

    line: float | None = None  # None: the model's own line
    forced: torch.Tensor | None = None  # batch, time: look exactly here, whatever the surprise
    forget_every: int = 0  # a fresh memory every so many letters (0 is never)
    ahead_every: int = 0  # spell ahead from every so many letters (0 is never)


class Rule(NamedTuple):
    """The rule for one letter."""

    line: float
    forced: torch.Tensor | None
    ahead: bool


class ThoughtBlocksFive(ThoughtBlocksFour):
    """Attention as the record, a memory moved by news, and intuition that feels, then writes."""

    config: ThoughtConfigFive

    def __init__(self, config: ThoughtConfigFive) -> None:
        """Create the blocks, and the table that turns letters into news."""
        super().__init__(config)
        self.news = nn.Embedding(BYTE_VALUES, config.width)
        nn.init.normal_(self.news.weight, std=INIT_STD)

    def begin(self, batch: int) -> StateFive:
        """Return a fresh memory, which expects every letter equally."""
        four = super().begin(batch)
        flat = four.alpha.new_full((batch, BYTE_VALUES), -math.log(BYTE_VALUES))
        return StateFive(*four, flat)

    def surprise_and_news(
        self, letter: torch.Tensor, state: StateFive
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the bits the last answer paid for this letter, and the part it did not expect."""
        expected = state.expected.detach()
        surprise = -expected.gather(1, letter[:, None])[:, 0] / LOG2
        return surprise, self.news(letter) - expected.exp() @ self.news.weight

    def new_letter(self, state: StateFive) -> StateFive:
        """Mark where the D pairs stand as a letter begins."""
        return state._replace(start=self.synchrony(state).chunk(GROUPS, -1)[2])

    def move(self, heard: torch.Tensor, state: StateFive) -> StateFive:
        """Move the memory one tick, and note how far the D pairs have come this letter."""
        moved = self.rivals(heard, state)
        return moved._replace(change=self.synchrony(moved).chunk(GROUPS, -1)[2] - state.start)

    def spell_ahead(self, state: StateFive) -> torch.Tensor:
        """Return the guesses of the memory run on with no news: ahead, batch, 256."""
        blind = state.alpha.new_zeros(len(state.alpha), self.config.width)
        guesses = []
        for _ in range(self.config.ahead):
            state = self.move(blind, self.new_letter(state))
            guesses.append(self.guess(blind, self.signal(state))[0])
        return torch.stack(guesses)

    def letter(
        self, context: Context, place: int, letter: torch.Tensor, state: StateFive, rule: Rule
    ) -> tuple[StateFive, StepFive]:
        """Hear the news of this letter, feel the next one, and look back only if surprised."""
        surprise, news = self.surprise_and_news(letter, state)
        state = self.move(news, self.new_letter(state))
        signal, blind = self.signal(state), news.new_zeros(news.shape)
        feeling = self.guess(blind, signal)[0]
        looked = surprise > rule.line if rule.forced is None else rule.forced
        answer = feeling
        if bool(looked.any()):
            seen = self.look(context, place, torch.einsum("bkp,kpw->bw", signal, self.ask))
            moved = self.move(seen, state)
            answer = torch.where(looked[:, None], self.guess(seen, self.signal(moved))[0], feeling)
            state = keep(looked, moved, state)
        state = state._replace(expected=answer)
        ahead = self.spell_ahead(state) if rule.ahead else None
        return state, StepFive(feeling, answer, looked, surprise, state.change, ahead)

    def run(
        self,
        text: torch.Tensor,
        state: StateFive | None = None,
        reading: Reading | None = None,
        past: torch.Tensor | None = None,
    ) -> tuple[StateFive, list[StepFive], torch.Tensor]:
        """Read a text after the record `past`; return the memory, every step, and the record."""
        reading, steps = reading or Reading(), []
        line = self.config.surprise_line if reading.line is None else reading.line
        mind = self.begin(len(text)) if state is None else state
        past = text[:, :0] if past is None else past
        for start in range(0, text.shape[1], self.config.chunk):
            window = torch.cat([past, text[:, start : start + self.config.chunk]], 1)
            window = window[:, -self.config.context :]
            context, size = self.read(window), min(self.config.chunk, text.shape[1] - start)
            for place in range(size):
                done = start + place
                mind, step = self.letter(
                    context, window.shape[1] - size + place, text[:, done],
                    self.fresh(mind, done, reading), self.rule(reading, line, done)
                )
                steps.append(step)
            past = window
        return mind, steps, past

    def fresh(self, mind: StateFive, done: int, reading: Reading) -> StateFive:
        """Return a fresh memory where the reading asks for one, else the memory as it is."""
        if reading.forget_every and done % reading.forget_every == 0:
            return self.begin(len(mind.alpha))
        return mind

    def rule(self, reading: Reading, line: float, done: int) -> Rule:
        """Return the rule for the letter at this place."""
        forced = None if reading.forced is None else reading.forced[:, done]
        ahead = bool(reading.ahead_every) and done % reading.ahead_every == 0
        return Rule(line, forced, ahead)
