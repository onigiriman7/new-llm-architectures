"""Checks of version 4: no leaks, a feeling that never sees the text, kept guesses, the loss."""

from __future__ import annotations

import pytest
import torch

from planspell.thought_blocks import detached
from planspell.thought_blocks_four import ThoughtBlocksFour, ThoughtConfigFour
from sessions.thoughts.train_four import tick_costs

SMALL = ThoughtConfigFour(width=32, layers=2, context=8, neuron_hidden=4, size=12)


@pytest.fixture(name="model")
def make_model() -> ThoughtBlocksFour:
    """Return a small model whose memory is already heard."""
    torch.manual_seed(0)
    model = ThoughtBlocksFour(SMALL).double()
    with torch.no_grad():
        for weight in (model.voice, model.ask):
            weight.normal_(std=0.5)
    return model


def make_text(seed: int, time: int = 24) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, time), generator=torch.Generator().manual_seed(seed))


def test_future_changes_nothing_before(model: ThoughtBlocksFour) -> None:
    """Nothing about a letter may depend on later letters."""
    text, changed = make_text(1), make_text(1)
    changed[:, 12:] = make_text(2)[:, 12:]
    for one, two in zip(model.run(text)[1][:12], model.run(changed)[1][:12]):
        for a, b in zip(one, two):
            assert torch.allclose(a.double(), b.double(), atol=1e-9)


def test_the_feeling_never_sees_the_letter_it_is_on(model: ThoughtBlocksFour) -> None:
    """Tick 0 depends only on the memory: a different current letter changes it not at all."""
    text, changed = make_text(3), make_text(3)
    changed[:, 10] = (changed[:, 10] - 97 + 1) % 26 + 97
    one, two = model.run(text)[1][10], model.run(changed)[1][10]
    assert torch.allclose(one.guesses[0], two.guesses[0], atol=1e-12)
    assert not torch.allclose(one.guesses[1], two.guesses[1], atol=1e-6)


def test_the_mind_can_be_cut_and_carried_on(model: ThoughtBlocksFour) -> None:
    """Cutting a text at a block edge and carrying the mind over changes nothing."""
    text = make_text(4)
    whole = model.run(text)[1]
    state, first = model.run(text[:, :8])
    rest = model.run(text[:, 8:], detached(state))[1]
    for one, two in zip(whole, first + rest):
        assert torch.allclose(one.guesses, two.guesses, atol=1e-9)
        assert torch.allclose(one.change, two.change, atol=1e-9)


def test_a_text_that_stops_keeps_its_guess() -> None:
    """Once sure, a text stops looking: later ticks repeat its guess and do not run."""
    torch.manual_seed(0)
    model = ThoughtBlocksFour(ThoughtConfigFour(**{**SMALL.__dict__, "threshold": -1.0})).double()
    step = model.run(make_text(5, 4))[1][-1]
    assert bool(step.ran[0].all()) and not bool(step.ran[1:].any())
    for tick in step.guesses[1:]:
        assert torch.equal(tick, step.guesses[0])


def test_the_loss_reaches_the_memory_through_the_feeling(model: ThoughtBlocksFour) -> None:
    """The feeling trains the memory and its voice; on the first letter, before any look, not
    attention (later, attention learns through the memory it fed)."""
    text = make_text(6, 9)
    steps = model.run(text[:, :-1])[1]
    cost, unsure = tick_costs(steps, text[:, 1:])
    assert cost.shape == unsure.shape == (1 + SMALL.ticks, 3, 8)
    cost[0, :, 0].mean().backward()
    assert model.voice.grad is not None and float(model.voice.grad.abs().sum()) > 0
    assert model.rivals.start_neurons.grad is not None
    assert model.lookup.weight.grad is None or float(model.lookup.weight.grad.abs().sum()) == 0.0
