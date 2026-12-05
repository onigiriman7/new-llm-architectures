"""Checks of the four-block model: no leaks, one letter at a time, one loss reaches everything."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from planspell.four_blocks import FourBlocks, FourBlocksConfig
from planspell.four_blocks_loss import letter_costs, training_loss

SMALL = FourBlocksConfig(
    width=32, layers=2, context=16, neurons=24, neuron_hidden=4, pairs=20, threshold=2.0
)
BLOCKS = {
    "attention": ("token", "position", "layers", "norm", "lookup", "attended"),
    "reason": ("reason",),
    "intuition": ("intuition",),
    "awareness": ("awareness",),
}


@pytest.fixture(name="model")
def make_model() -> FourBlocks:
    """Return a small untrained model whose letters take different numbers of ticks."""
    torch.manual_seed(0)
    model = FourBlocks(SMALL).double()
    with torch.no_grad():
        model.intuition[-1].weight.mul_(20)
        model.awareness[-1].weight.mul_(20)
        seen = torch.stack([letter.confidence for letter in model(make_text(0))])
    model.config = replace(SMALL, threshold=float(seen.median()))
    return model


def make_text(seed: int) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, 16), generator=torch.Generator().manual_seed(seed))


def test_future_changes_nothing_before(model: FourBlocks) -> None:
    """Guesses up to a letter must not depend on later letters."""
    text, changed = make_text(1), make_text(1)
    changed[:, 8:] = make_text(2)[:, 8:]
    for one, two in zip(model(text)[:8], model(changed)[:8]):
        assert torch.allclose(one.log_probs, two.log_probs, atol=1e-9)
        assert torch.equal(one.ran, two.ran)


def test_one_letter_at_a_time_matches(model: FourBlocks) -> None:
    """A decoder that only has the past must get the same guesses."""
    text = make_text(3)
    whole = model(text)
    for length in (1, 5, 16):
        last = model(text[:, :length])[-1]
        assert torch.allclose(last.log_probs, whole[length - 1].log_probs, atol=1e-9)


def test_letters_take_different_numbers_of_ticks(model: FourBlocks) -> None:
    """Otherwise the checks above would not cover stopping early."""
    ticks = torch.stack([letter.ran.sum(0) for letter in model(make_text(4))])
    assert len(ticks.unique()) > 1


def test_stopping_freezes_the_mind(model: FourBlocks) -> None:
    """A text that has stopped must not be changed by the ticks other texts still take."""
    text = make_text(5)
    together = model(text)
    for row in range(len(text)):
        alone = model(text[row : row + 1])
        for one, two in zip(together, alone):
            assert torch.allclose(one.log_probs[0, row], two.log_probs[0, 0], atol=1e-9)


def test_one_loss_teaches_every_block(model: FourBlocks) -> None:
    """Every parameter of all four blocks gets a signal from the one loss."""
    text = make_text(6)
    training_loss(letter_costs(model(text), text)).backward()
    for name, weight in model.named_parameters():
        assert weight.grad is not None and float(weight.grad.abs().sum()) > 0, name
    assert {n.split(".")[0] for n, _ in model.named_parameters()} == set(sum(BLOCKS.values(), ()))


def test_answer_is_the_most_confident_tick_that_ran(model: FourBlocks) -> None:
    """The loss must never use a tick that would not have been taken."""
    text = make_text(7)
    costs = letter_costs(model(text), text)
    assert bool((costs.best <= costs.answer + 1e-12).all())
    assert float(costs.best.detach().max()) < 1e3


def test_without_memory_letters_together_match_one_by_one(model: FourBlocks) -> None:
    """Training all letters at once must be the same as a fresh mind for each letter."""
    text = make_text(8)
    for pick in (False, True):
        model.config = replace(model.config, memory=False, pick=pick)
        together, context = model(text), model.read(text)
        for place, letter in enumerate(together):
            _, alone = model.letter(context, place, model.start(len(text)))
            assert torch.allclose(letter.log_probs, alone.log_probs, atol=1e-9)
            assert torch.equal(letter.ran, alone.ran)


def test_picking_is_all_or_nothing_and_still_teaches_awareness(model: FourBlocks) -> None:
    """Every choice is exactly look or think, and awareness still gets a signal."""
    model.config = replace(model.config, memory=False, pick=True)
    text = make_text(9)
    letters = model(text)
    choices = torch.stack([letter.think for letter in letters])
    rounded = choices.detach().round()
    assert torch.allclose(choices.detach(), rounded, atol=1e-12)
    assert set(rounded.unique().tolist()) <= {0.0, 1.0}
    training_loss(letter_costs(letters, text)).backward()
    assert float(model.awareness[-1].weight.grad[0].abs().sum()) > 0
