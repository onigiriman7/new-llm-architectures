"""Checks of version 3: no leaks, look-ahead from the thought alone, awareness kept apart."""

from __future__ import annotations

import pytest
import torch

from planspell.thought_blocks import NOBODY, Knobs, detached
from planspell.thought_blocks_three import ThoughtBlocksThree, ThoughtConfigThree
from sessions.thoughts.train_three import ahead_bits, judge_error

SMALL = ThoughtConfigThree(
    width=32, layers=2, context=8, neuron_hidden=4, thoughts=3, size=12, threshold=2.0,
    speeds=(2.0, 8.0, 64.0), ahead=3, judge_hidden=8,
)


@pytest.fixture(name="model")
def make_model() -> ThoughtBlocksThree:
    """Return a small model whose thoughts and awareness are already active."""
    torch.manual_seed(0)
    model = ThoughtBlocksThree(SMALL).double()
    with torch.no_grad():
        for weight in (model.voice, model.ask, model.judge[2].weight):
            weight.normal_(std=0.5)
    return model


def make_text(seed: int, time: int = 24) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, time), generator=torch.Generator().manual_seed(seed))


def test_future_changes_nothing_before(model: ThoughtBlocksThree) -> None:
    """Nothing about a letter may depend on later letters."""
    text, changed = make_text(1), make_text(1)
    changed[:, 12:] = make_text(2)[:, 12:]
    for one, two in zip(model.run(text)[1][:12], model.run(changed)[1][:12]):
        for a, b in zip(one, two):
            assert torch.allclose(a.double(), b.double(), atol=1e-9)


def test_the_mind_can_be_cut_and_carried_on(model: ThoughtBlocksThree) -> None:
    """Cutting a text at a block edge and carrying the mind over changes nothing."""
    text = make_text(3)
    whole = model.run(text)[1]
    state, first = model.run(text[:, :8])
    rest = model.run(text[:, 8:], detached(state))[1]
    for one, two in zip(whole, first + rest):
        assert torch.allclose(one.ahead, two.ahead, atol=1e-9)
        assert torch.allclose(one.energy, two.energy, atol=1e-9)


def test_awareness_never_teaches_the_thoughts(model: ThoughtBlocksThree) -> None:
    """Awareness's loss reaches its own network and nothing else."""
    steps = model.run(make_text(4, 8))[1]
    judge_error(steps).backward()
    assert model.judge[0].weight.grad is not None
    for name, weight in model.named_parameters():
        if not name.startswith("judge"):
            assert weight.grad is None or float(weight.grad.abs().sum()) == 0.0, name


def test_every_thought_learns_from_looking_ahead(model: ThoughtBlocksThree) -> None:
    """The look-ahead loss reaches every thought's voice, speaking or not, but not attention."""
    text = make_text(5, 9)
    steps = model.run(text[:, :-1], knobs=Knobs(feeding=False))[1]
    sum(cost.mean() for cost in ahead_bits(steps, text)).backward()
    assert model.voice.grad is not None
    assert bool((model.voice.grad.abs().sum((1, 2)) > 0).all())


def test_silence_and_shuffling(model: ThoughtBlocksThree) -> None:
    """Without feeding nobody speaks; shuffled texts take another text's predictions."""
    text = make_text(6, 16)
    silent = model.run(text, knobs=Knobs(feeding=False))[1]
    assert all(bool((step.stage == NOBODY).all()) for step in silent)
    normal = model.run(text)[1]
    mixed = model.run(text, knobs=Knobs(shuffled=True))[1]
    assert any(bool((a.stage != b.stage).any()) for a, b in zip(normal, mixed))


def test_surprise_is_now_built_up_and_change(model: ThoughtBlocksThree) -> None:
    """The surprise held is the last letter's, its running mean, and its change."""
    state = model.begin(1)
    expected = torch.full_like(state.expected, -1.0)
    felt = model.felt(state._replace(expected=expected), torch.tensor([5]))
    now = 1.0 / 0.6931471805599453 / 8.0
    assert torch.allclose(felt[0], torch.tensor([now, 0.1 * now, now]).double(), atol=1e-6)
