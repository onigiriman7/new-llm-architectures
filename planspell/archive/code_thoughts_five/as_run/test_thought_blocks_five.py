"""Checks of version 5: no leaks, cut and carry, the surprise line, attention used only to look."""

from __future__ import annotations

import pytest
import torch

from planspell.thought_blocks import detached
from planspell.thought_blocks_five import Reading, ThoughtBlocksFive, ThoughtConfigFive

SMALL = ThoughtConfigFive(width=32, layers=2, context=16, chunk=8, neuron_hidden=4, size=12)
NEVER, ALWAYS = Reading(line=1e9), Reading(line=0.0)


@pytest.fixture(name="model")
def make_model() -> ThoughtBlocksFive:
    """Return a small model whose memory is already heard and asks."""
    torch.manual_seed(0)
    model = ThoughtBlocksFive(SMALL).double()
    with torch.no_grad():
        for weight in (model.voice, model.ask):
            weight.normal_(std=0.5)
    return model


def make_text(seed: int, time: int = 40) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, time), generator=torch.Generator().manual_seed(seed))


def test_future_changes_nothing_before(model: ThoughtBlocksFive) -> None:
    """Nothing about a letter may depend on later letters, looking or not."""
    text, changed = make_text(1), make_text(1)
    changed[:, 20:] = make_text(2)[:, 20:]
    for reading in (ALWAYS, Reading(line=4.0)):
        for one, two in zip(model.run(text, None, reading)[1][:20],
                            model.run(changed, None, reading)[1][:20]):
            assert torch.allclose(one.answer, two.answer, atol=1e-9)
            assert torch.equal(one.looked, two.looked)


def test_the_mind_and_the_record_can_be_cut_and_carried_on(model: ThoughtBlocksFive) -> None:
    """Cutting a text at a chunk edge and carrying memory and record over changes nothing."""
    text = make_text(4)
    whole = model.run(text, None, ALWAYS)[1]
    state, first, past = model.run(text[:, :24], None, ALWAYS)
    rest = model.run(text[:, 24:], detached(state), ALWAYS, past)[1]
    for one, two in zip(whole, first + rest):
        assert torch.allclose(one.answer, two.answer, atol=1e-9)
        assert torch.allclose(one.feeling, two.feeling, atol=1e-9)


def test_the_line_decides_looking(model: ThoughtBlocksFive) -> None:
    """At line 0 every letter looks; above any surprise none does and the feeling is written."""
    for step in model.run(make_text(5), None, ALWAYS)[1]:
        assert bool(step.looked.all())
    for step in model.run(make_text(5), None, NEVER)[1]:
        assert not bool(step.looked.any())
        assert torch.equal(step.answer, step.feeling)


def test_without_a_look_attention_is_never_used(model: ThoughtBlocksFive) -> None:
    """When nothing looks, changing attention's weights changes nothing."""
    text = make_text(6)
    before = [step.answer for step in model.run(text, None, NEVER)[1]]
    with torch.no_grad():
        model.lookup.weight.normal_()
    after = [step.answer for step in model.run(text, None, NEVER)[1]]
    for one, two in zip(before, after):
        assert torch.equal(one, two)


def test_forced_looks_and_a_fresh_memory(model: ThoughtBlocksFive) -> None:
    """Forced looks override the line, and a fresh memory is surprised by its first letter."""
    text = make_text(7)
    forced = torch.zeros(text.shape, dtype=torch.bool)
    forced[:, ::3] = True
    steps = model.run(text, None, Reading(line=0.0, forced=forced))[1]
    assert [bool(step.looked.all()) for step in steps] == forced[0].tolist()
    first = model.run(text, None, Reading(line=7.9))[1][0]
    assert bool(first.looked.all())
    assert torch.allclose(first.surprise, torch.full((3,), 8.0).double())


def test_the_loss_reaches_the_memory_through_the_feeling(model: ThoughtBlocksFive) -> None:
    """The feeling trains the memory, its voice and the news, but not attention."""
    steps = model.run(make_text(8, 9), None, Reading(line=0.0, ahead_every=4))[1]
    assert steps[4].ahead is not None and steps[4].ahead.shape == (SMALL.ahead, 3, 256)
    assert steps[3].ahead is None
    steps[5].feeling.sum().backward()
    for weight in (model.voice, model.news.weight, model.rivals.start_neurons):
        assert weight.grad is not None and float(weight.grad.abs().sum()) > 0
    assert model.lookup.weight.grad is not None  # through the looks of earlier letters
    model.zero_grad()
    model.run(make_text(8, 9), None, NEVER)[1][5].feeling.sum().backward()
    assert model.lookup.weight.grad is None or float(model.lookup.weight.grad.abs().sum()) == 0.0
