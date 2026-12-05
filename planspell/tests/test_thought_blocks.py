"""Checks of the competing thoughts: no leaks, honest dopamine, one voice at a time."""

from __future__ import annotations

import pytest
import torch

from planspell.thought_blocks import NOBODY, Knobs, ThoughtBlocks, ThoughtConfig, detached

SMALL = ThoughtConfig(
    width=32, layers=2, context=8, neuron_hidden=4, thoughts=3, size=12, threshold=2.0
)


@pytest.fixture(name="model")
def make_model() -> ThoughtBlocks:
    """Return a small model whose thoughts are already loud and ask attention for things."""
    torch.manual_seed(0)
    model = ThoughtBlocks(SMALL).double()
    with torch.no_grad():
        model.voice.normal_(std=0.5)
        model.ask.normal_(std=0.5)
    return model


def make_text(seed: int, time: int = 24) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, time), generator=torch.Generator().manual_seed(seed))


def test_future_changes_nothing_before(model: ThoughtBlocks) -> None:
    """What was said, the stage and the energies must not depend on later letters."""
    text, changed = make_text(1), make_text(1)
    changed[:, 12:] = make_text(2)[:, 12:]
    for one, two in zip(model.run(text)[1][:12], model.run(changed)[1][:12]):
        for a, b in zip(one, two):
            assert torch.allclose(a.double(), b.double(), atol=1e-9)


def test_thoughts_run_on_from_block_to_block(model: ThoughtBlocks) -> None:
    """Cutting a text at a block edge, and carrying the mind over, changes nothing."""
    text = make_text(3)
    whole = model.run(text)[1]
    state, first = model.run(text[:, :8])
    rest = model.run(text[:, 8:], detached(state))[1]
    for one, two in zip(whole, first + rest):
        assert torch.allclose(one.candidates, two.candidates, atol=1e-9)


def test_attention_sees_only_its_block_but_thoughts_remember(model: ThoughtBlocks) -> None:
    """Habits at a block ignore earlier blocks; a fresh mind is different from a carried one."""
    text, other = make_text(4), make_text(4)
    other[:, :8] = make_text(5)[:, :8]
    assert torch.allclose(model.habits(text[:, 8:16]), model.habits(other[:, 8:16]))
    one, two = model.run(text)[1][12], model.run(other)[1][12]
    assert not torch.allclose(one.candidates[:, 1:], two.candidates[:, 1:], atol=1e-6)


def test_dopamine_is_bits_saved_over_habit(model: ThoughtBlocks) -> None:
    """Dopamine at a letter compares last letter's candidates on the letter now revealed."""
    text = make_text(6)
    steps = model.run(text)[1]
    told = steps[4].candidates.gather(2, text[:, 5][:, None, None].expand(-1, 4, 1))[..., 0]
    saved = ((told[:, 1:] - told[:, :1]) / torch.log(torch.tensor(2.0).double())).clamp(-4, 4)
    assert torch.allclose(steps[5].dopamine, saved, atol=1e-6)


def test_knobs_cut_what_they_name(model: ThoughtBlocks) -> None:
    """Without feeding nobody gets energy; without tiring nobody tires; shuffling moves texts."""
    text = make_text(7)
    cold = model.run(text, knobs=Knobs(feeding=False))[1]
    assert all(bool((s.energy == 0).all()) and bool((s.stage == NOBODY).all()) for s in cold)
    assert all(bool((s.tired == 0).all()) for s in model.run(text, knobs=Knobs(tiring=False))[1])
    plain, mixed = (model.run(text[:, :2], knobs=Knobs(shuffled=x))[1][1] for x in (False, True))
    assert torch.allclose(mixed.dopamine, plain.dopamine.roll(1, 0))


def test_fresh_minds_come_when_asked(model: ThoughtBlocks) -> None:
    """Forgetting at block edges makes each block independent of what came before."""
    text = make_text(8)
    forgetful = model.run(text, knobs=Knobs(forget_every=8))[1][8:16]
    alone = model.run(text[:, 8:16])[1]
    for one, two in zip(forgetful, alone):
        assert torch.allclose(one.candidates, two.candidates, atol=1e-9)


def test_only_the_thought_on_stage_learns(model: ThoughtBlocks) -> None:
    """The answer depends on the voice of the thought on stage, and on no other voice."""
    text = make_text(9)
    steps = model.run(text, knobs=Knobs(explore=1.0))[1]
    step = steps[-1]
    grads = torch.autograd.grad(step.answer[0, 5], model.voice)[0]
    used = {int(k) for k in grads.abs().sum(dim=(1, 2)).nonzero().flatten()}
    assert used <= {int(step.stage[0]) - 1} | {int(s.stage[0]) - 1 for s in steps}


def test_version_one_lets_silence_hold(model: ThoughtBlocks) -> None:
    """In version 1 nobody keeps the stage against a thought weaker than the hold."""
    many = model.config.thoughts
    none = torch.zeros(1, many).double()
    energy = none.clone()
    energy[0, 1] = model.config.hold / 2
    state = model.begin(1)._replace(energy=energy)
    assert int(model.choose(state, none, Knobs()).stage[0]) == NOBODY
