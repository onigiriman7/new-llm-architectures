"""Write by feel, look back only when surprised: version 2 of the design, in one readable file.

This is the model of the report's "version 2" (`thought_blocks_five.py`, which it was trained as,
builds the same model on top of four earlier designs). `tests/test_feeling.py` checks that the two
give exactly the same numbers, and `from_trained` loads the trained weights into this one.

The model reads text one byte ("letter") at a time and has two parts:
- The record: ordinary causal attention over the last `context` letters. It holds the text as it
  is, and is read only when asked.
- The memory: a small, fixed set of neurons that runs on from letter to letter. Each neuron has its
  own tiny network over its last few inputs. The memory is read through synchrony: how much chosen
  pairs of neurons move together, faded over about 2 letters (P), about 64 letters (I), and how far
  a third, fast group moved during the letter (D).

Each letter:
1. Surprise: the bits the last answer paid for the letter that arrived.
2. News: that letter's vector minus the vector the last answer expected. The memory hears only this.
3. The feeling: a guess at the next letter from the memory alone.
4. If the surprise is above the line, the memory asks the record a question, what it finds moves
   the memory once more, and the guess is made again. Otherwise the feeling is the answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional

from planspell.plain_model import BYTE_VALUES, INIT_STD, Block, initialise

LOG2 = math.log(2)
TICKS_PER_LETTER = 2.5  # how fade speeds were counted in earlier designs; kept so numbers match
PAIR_SEED = 1  # which neuron pairs are watched is drawn once, from this seed


@dataclass(frozen=True)
class FeelingConfig:
    """Sizes and settings of version 2, as trained."""

    width: int = 192
    heads: int = 4
    layers: int = 3  # of the record's attention
    context: int = 192  # letters the record holds
    chunk: int = 64  # letters read at a time; the record keeps what came before them
    neurons: int = 96  # and as many watched pairs: a third each for P, I and D
    history: int = 4  # inputs each neuron remembers
    neuron_hidden: int = 8  # size of each neuron's own network
    fast: float = 2.0  # letters the P and D pairs remember for
    slow: float = 64.0  # letters the I pairs remember for
    surprise_line: float = 3.0  # bits: look back only when the last answer paid more than this
    ahead: int = 4  # letters spelled from memory alone, as training asks


class Memory(NamedTuple):
    """What runs on from letter to letter. Sizes: batch, ..."""

    inputs: torch.Tensor  # batch, neurons, history: each neuron's last few inputs
    neurons: torch.Tensor  # batch, neurons
    together: torch.Tensor  # batch, pairs: faded sum of each pair's products
    weight: torch.Tensor  # batch, pairs: faded count, to turn the sum into an average
    start: torch.Tensor  # batch, pairs / 3: the D pairs' synchrony when this letter began
    change: torch.Tensor  # batch, pairs / 3: how far the D pairs have moved this letter
    expected: torch.Tensor  # batch, 256: the last answer, as log probabilities


class Step(NamedTuple):
    """What happened at one letter; the guesses are for the letter after it."""

    feeling: torch.Tensor  # batch, 256: from the memory alone
    answer: torch.Tensor  # batch, 256: what was written
    looked: torch.Tensor  # batch
    surprise: torch.Tensor  # batch: bits the last answer paid for this letter


class Record(nn.Module):
    """Causal attention over the recent text, that answers a question about it."""

    def __init__(self, config: FeelingConfig) -> None:
        """Create the attention layers and the question-and-answer heads."""
        super().__init__()
        width, self.heads = config.width, config.heads
        self.letters = nn.Embedding(BYTE_VALUES, width)
        self.places = nn.Embedding(config.context, width)
        self.layers = nn.ModuleList([Block(width, config.heads) for _ in range(config.layers)])
        self.norm = nn.LayerNorm(width)
        self.lookup = nn.Linear(width, 3 * width)
        self.found = nn.Linear(width, width)
        self.apply(initialise)
        for layer in self.layers:
            for linear in (layer.proj, layer.fc_out):
                nn.init.normal_(linear.weight, std=INIT_STD / math.sqrt(2 * config.layers))

    def read(self, window: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run the attention layers over a window; keep keys, values and each letter's query."""
        batch, time = window.shape
        state = self.letters(window) + self.places(torch.arange(time))
        for layer in self.layers:
            state = layer(state)
        query, key, value = self.lookup(self.norm(state)).chunk(3, dim=-1)
        shape = (batch, time, self.heads, -1)
        return key.view(shape).transpose(1, 2), value.view(shape).transpose(1, 2), query

    def ask(self, read: tuple[torch.Tensor, ...], place: int, asked: torch.Tensor) -> torch.Tensor:
        """Attend from one place, over it and everything before it, with the memory's question."""
        keys, values, queries = read
        batch, heads, time, size = keys.shape
        query = (queries[:, place] + asked).view(batch, heads, 1, size)
        scores = query @ keys.transpose(2, 3) / math.sqrt(size)
        scores = scores.masked_fill(torch.arange(time) > place, -1e9)
        found = self.found((torch.softmax(scores, dim=-1) @ values).reshape(batch, -1))
        return found + queries[:, place] + asked  # what was asked travels on with what was found


class Neurons(nn.Module):
    """The memory's neurons: shared synapses, then each neuron's own network over its history."""

    def __init__(self, config: FeelingConfig) -> None:
        """Create the neurons, fix how fast each group of pairs fades, and choose the pairs."""
        super().__init__()
        size, hidden, heard = config.neurons, config.neuron_hidden, config.width + config.neurons
        self.norm = nn.LayerNorm(heard)
        self.enter = nn.Parameter(torch.randn(heard, 2 * size) / math.sqrt(heard))
        self.leave = nn.Parameter(torch.randn(2 * size, size) / math.sqrt(2 * size))
        scale = 1 / math.sqrt(hidden)
        self.first = nn.Parameter(torch.randn(size, config.history, hidden) * scale)
        self.bias = nn.Parameter(torch.zeros(size, hidden))
        self.second = nn.Parameter(torch.randn(size, hidden) * scale)
        self.start_inputs = nn.Parameter(torch.randn(size, config.history) * 0.1)
        self.start_neurons = nn.Parameter(torch.randn(size) * 0.1)
        third = size // 3
        speeds = torch.tensor([config.fast, config.slow, config.fast]).repeat_interleave(third)
        fade = torch.exp(-1 / (speeds * TICKS_PER_LETTER))
        self.register_buffer("fade", fade, persistent=False)  # fixed: rebuilt, never saved
        generator = torch.Generator().manual_seed(PAIR_SEED)
        for side in ("left", "right"):
            self.register_buffer(side, torch.randint(0, size, (size,), generator=generator))

    def products(self, neurons: torch.Tensor) -> torch.Tensor:
        """Return the product of each watched pair of neurons."""
        return neurons[:, self.left] * neurons[:, self.right]

    def forward(self, heard: torch.Tensor, memory: Memory) -> Memory:
        """Move every neuron one step, hearing `heard`, and update the pairs' synchrony."""
        joined = self.norm(torch.cat([heard, memory.neurons], dim=-1))
        new_input = functional.gelu(joined @ self.enter) @ self.leave
        inputs = torch.cat([memory.inputs[..., 1:], new_input[..., None]], dim=-1)
        hidden = torch.einsum("bnm,nmh->bnh", inputs, self.first) + self.bias
        neurons = (functional.relu(hidden) * self.second).sum(-1)
        together = self.fade * memory.together + self.products(neurons)
        return memory._replace(
            inputs=inputs, neurons=neurons, together=together, weight=self.fade * memory.weight + 1
        )


class Feeling(nn.Module):
    """The record, the memory, and intuition, which writes from the memory and what was found."""

    def __init__(self, config: FeelingConfig) -> None:
        """Create the parts."""
        super().__init__()
        self.config, width = config, config.width
        self.record, self.neurons = Record(config), Neurons(config)
        self.news = nn.Embedding(BYTE_VALUES, width)
        self.quiet = nn.LayerNorm(config.neurons // 3)  # each of P, I and D on the same scale
        self.voice = nn.Parameter(torch.randn(config.neurons, 4 * width) * INIT_STD)
        self.question = nn.Parameter(torch.zeros(config.neurons, width))
        self.see = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width))
        self.say = nn.Linear(4 * width, BYTE_VALUES)
        self.see.apply(initialise)
        self.say.apply(initialise)
        nn.init.normal_(self.news.weight, std=INIT_STD)

    def synchrony(self, memory: Memory) -> torch.Tensor:
        """Return how much each watched pair moves together: batch, pairs (P, then I, then D)."""
        return memory.together / torch.sqrt(memory.weight)

    def pid(self, memory: Memory) -> torch.Tensor:
        """Return P, I and D side by side, each quieted: batch, pairs."""
        p, i, _ = self.synchrony(memory).chunk(3, -1)
        return self.quiet(torch.stack([p, i, memory.change], 1)).flatten(1)

    def guess(self, found: torch.Tensor, memory: Memory) -> torch.Tensor:
        """Return intuition's guess at the next letter, as log probabilities."""
        hidden = functional.gelu(self.see(found) + self.pid(memory) @ self.voice)
        return functional.log_softmax(self.say(hidden), dim=-1)

    def begin(self, batch: int) -> Memory:
        """Return a fresh memory. It expects every letter equally, so its first letter surprises."""
        neurons = self.neurons.start_neurons.expand(batch, -1)
        together = self.neurons.products(neurons)
        start = together.chunk(3, -1)[2]  # the D pairs' synchrony; the count starts at 1
        flat = together.new_full((batch, BYTE_VALUES), -math.log(BYTE_VALUES))
        inputs = self.neurons.start_inputs.expand(batch, -1, -1)
        return Memory(inputs, neurons, together, torch.ones_like(together), start,
                      torch.zeros_like(start), flat)

    def move(self, heard: torch.Tensor, memory: Memory) -> Memory:
        """Move the memory one step, and note how far the D pairs have come this letter."""
        moved = self.neurons(heard, memory)
        return moved._replace(change=self.synchrony(moved).chunk(3, -1)[2] - memory.start)

    def hear(self, letter: torch.Tensor, memory: Memory) -> tuple[torch.Tensor, Memory]:
        """Return the surprise of the letter that arrived, and the memory moved by its news."""
        expected = memory.expected.detach()
        surprise = -expected.gather(1, letter[:, None])[:, 0] / LOG2
        news = self.news(letter) - expected.exp() @ self.news.weight
        memory = memory._replace(start=self.synchrony(memory).chunk(3, -1)[2])
        return surprise, self.move(news, memory)

    def letter(
        self, read: tuple[torch.Tensor, ...], place: int, letter: torch.Tensor, memory: Memory,
        line: float,
    ) -> tuple[Memory, Step]:
        """Hear one letter, feel the next, and look back at the record only if surprised."""
        surprise, memory = self.hear(letter, memory)
        nothing = memory.neurons.new_zeros(len(letter), self.config.width)
        feeling = self.guess(nothing, memory)
        looked, answer = surprise > line, feeling
        if bool(looked.any()):
            found = self.record.ask(read, place, self.pid(memory) @ self.question)
            moved = self.move(found, memory)
            answer = torch.where(looked[:, None], self.guess(found, moved), feeling)
            memory = Memory(*[torch.where(looked.view(-1, *[1] * (new.dim() - 1)), new, old)
                              for new, old in zip(moved, memory)])
        return memory._replace(expected=answer), Step(feeling, answer, looked, surprise)

    def spell_ahead(self, memory: Memory) -> torch.Tensor:
        """Return guesses at the next letters from memory alone, as if each guess came true."""
        nothing = memory.neurons.new_zeros(len(memory.neurons), self.config.width)
        guesses = []
        for _ in range(self.config.ahead):
            memory = memory._replace(start=self.synchrony(memory).chunk(3, -1)[2])
            memory = self.move(nothing, memory)
            guesses.append(self.guess(nothing, memory))
        return torch.stack(guesses)

    def forward(self, text: torch.Tensor, line: float | None = None) -> list[Step]:
        """Read a text from a fresh memory and an empty record; return every letter's step."""
        line = self.config.surprise_line if line is None else line
        memory, past, steps = self.begin(len(text)), text[:, :0], []
        for start in range(0, text.shape[1], self.config.chunk):
            chunk = text[:, start : start + self.config.chunk]
            window = torch.cat([past, chunk], 1)[:, -self.config.context :]
            read, first = self.record.read(window), window.shape[1] - chunk.shape[1]
            for place in range(chunk.shape[1]):
                memory, step = self.letter(read, first + place, chunk[:, place], memory, line)
                steps.append(step)
            past = window
        return steps


def renamed(trained: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return the weights of `thought_blocks_five.ThoughtBlocksFive` under this file's names."""
    names = {"token.": "record.letters.", "position.": "record.places.",
             "layers.": "record.layers.",
             "norm.": "record.norm.", "lookup.": "record.lookup.", "attended.": "record.found.",
             "intuition.see.": "see.", "intuition.say.": "say.", "rivals.": "neurons.",
             "ask": "question", "neurons.start_trace": "neurons.start_inputs"}
    weights = {}
    for name, value in trained.items():
        for old, new in names.items():
            if name.startswith(old):
                name = new + name[len(old) :]
        if name == "neurons.decay":
            continue  # the fade speeds are fixed, and rebuilt from the config
        single_memory = name.startswith("neurons.") and not name.startswith("neurons.norm")
        weights[name] = value[0] if single_memory or name in ("voice", "question") else value
    return weights


def from_trained(path: str) -> Feeling:
    """Load the weights saved by `train_five.py` into this model."""
    model = Feeling(FeelingConfig())
    model.load_state_dict(renamed(torch.load(path, map_location="cpu")))
    return model.eval()
