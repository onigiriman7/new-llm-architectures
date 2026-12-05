"""Checks of the readable version 2 (`feeling.py`): no leaks, and the same numbers as trained."""

from __future__ import annotations

import pytest
import torch

from planspell.feeling import Feeling, FeelingConfig, renamed
from planspell.thought_blocks_five import Reading, ThoughtBlocksFive, ThoughtConfigFive

OLD = ThoughtConfigFive(width=32, layers=2, context=16, chunk=8, neuron_hidden=4, size=12)
NEW = FeelingConfig(width=32, layers=2, context=16, chunk=8, neuron_hidden=4, neurons=12)
LINES = (0.0, 4.0, 1e9)  # every letter looks, some do, none does


@pytest.fixture(name="pair")
def make_pair() -> tuple[ThoughtBlocksFive, Feeling]:
    """Return the model as trained and the readable one, with the same random weights."""
    torch.manual_seed(0)
    old = ThoughtBlocksFive(OLD).double()
    with torch.no_grad():
        for weight in (old.voice, old.ask):
            weight.normal_(std=0.5)
    new = Feeling(NEW).double()
    new.load_state_dict(renamed(old.state_dict()))
    return old.eval(), new.eval()


def make_text(seed: int, time: int = 40) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, time), generator=torch.Generator().manual_seed(seed))


def test_the_same_numbers_as_trained(pair: tuple[ThoughtBlocksFive, Feeling]) -> None:
    """Every guess, look and surprise matches the model as trained, at every line."""
    old, new = pair
    text = make_text(1)
    for line in LINES:
        before = old.run(text, None, Reading(line=line))[1]
        after = new(text, line)
        for one, two in zip(before, after):
            assert torch.allclose(one.feeling, two.feeling, atol=1e-10)
            assert torch.allclose(one.answer, two.answer, atol=1e-10)
            assert torch.equal(one.looked, two.looked)
            assert torch.allclose(one.surprise, two.surprise, atol=1e-10)


def test_spelling_ahead_matches(pair: tuple[ThoughtBlocksFive, Feeling]) -> None:
    """Spelling ahead from a fresh memory matches the model as trained."""
    old, new = pair
    assert torch.allclose(old.spell_ahead(old.begin(3)), new.spell_ahead(new.begin(3)), atol=1e-10)


def test_future_changes_nothing_before(pair: tuple[ThoughtBlocksFive, Feeling]) -> None:
    """Nothing about a letter may depend on later letters."""
    new = pair[1]
    text, changed = make_text(2), make_text(2)
    changed[:, 20:] = make_text(3)[:, 20:]
    for one, two in zip(new(text, 4.0)[:20], new(changed, 4.0)[:20]):
        assert torch.allclose(one.answer, two.answer, atol=1e-10)
        assert torch.equal(one.looked, two.looked)
