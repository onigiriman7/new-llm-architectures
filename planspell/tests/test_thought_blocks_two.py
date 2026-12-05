"""Checks of version 2: no leaks, different speeds, no advantage for silence."""

from __future__ import annotations

import pytest
import torch

from planspell.thought_blocks import Knobs, detached
from planspell.thought_blocks_two import ThoughtBlocksTwo, ThoughtConfigTwo

SMALL = ThoughtConfigTwo(
    width=32, layers=2, context=8, neuron_hidden=4, thoughts=3, size=12, threshold=2.0,
    speeds=(2.0, 8.0, 64.0),
)


@pytest.fixture(name="model")
def make_model() -> ThoughtBlocksTwo:
    """Return a small model whose thoughts are already loud."""
    torch.manual_seed(0)
    model = ThoughtBlocksTwo(SMALL).double()
    with torch.no_grad():
        for weight in (model.voice, model.ask):
            weight.normal_(std=0.5)
    return model


def make_text(seed: int, time: int = 24) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, time), generator=torch.Generator().manual_seed(seed))


def test_future_changes_nothing_before(model: ThoughtBlocksTwo) -> None:
    """Nothing about a letter may depend on later letters."""
    text, changed = make_text(1), make_text(1)
    changed[:, 12:] = make_text(2)[:, 12:]
    for one, two in zip(model.run(text)[1][:12], model.run(changed)[1][:12]):
        for a, b in zip(one, two):
            assert torch.allclose(a.double(), b.double(), atol=1e-9)


def test_the_mind_can_be_cut_and_carried_on(model: ThoughtBlocksTwo) -> None:
    """Cutting a text at a block edge and carrying the mind over changes nothing."""
    text = make_text(3)
    whole = model.run(text)[1]
    state, first = model.run(text[:, :8])
    rest = model.run(text[:, 8:], detached(state))[1]
    for one, two in zip(whole, first + rest):
        assert torch.allclose(one.candidates, two.candidates, atol=1e-9)


def test_slow_thoughts_change_less_per_tick(model: ThoughtBlocksTwo) -> None:
    """One tick moves a slow thought's neurons less than a fast one's."""
    before = model.begin(3)
    after = model.rivals(torch.randn(3, 32).double(), before)
    moved = (after.neurons - before.neurons).abs().mean(dim=(0, 2))
    assert moved[0] > moved[1] > moved[2]


def test_only_the_speaker_learns(model: ThoughtBlocksTwo) -> None:
    """Scoring the silent thoughts gives no gradient to their voices."""
    _, steps = model.run(make_text(4, 8), knobs=Knobs(feeding=False))
    steps[-1].answer.sum().backward()
    assert model.voice.grad is None or float(model.voice.grad.abs().sum()) == 0.0


def test_silence_has_no_advantage(model: ThoughtBlocksTwo) -> None:
    """The smallest positive energy is enough to take the stage from nobody."""
    none = torch.zeros(1, 3).double()
    energy = none.clone()
    energy[0, 2] = 0.01
    assert int(model.choose(model.begin(1)._replace(energy=energy), none, Knobs()).stage[0]) == 3
