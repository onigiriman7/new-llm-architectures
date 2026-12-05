"""Checks of the focus model: no leaks, habits work alone, focus has a fixed total."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from planspell.focus_blocks import FocusBlocks, FocusConfig
from planspell.four_blocks_loss import answer_only_loss, letter_costs

SMALL = FocusConfig(
    width=32, layers=2, context=16, neurons=24, neuron_hidden=4, pairs=20, threshold=2.0, pick=True
)
BLOCKS = {
    "attention": ("token", "position", "layers", "norm", "lookup", "attended"),
    "reason": ("reason",),
    "intuition": ("intuition",),
    "awareness": ("awareness",),
}


@pytest.fixture(name="model")
def make_model() -> FocusBlocks:
    """Return a small model in which reason is already heard and awareness already acts."""
    torch.manual_seed(0)
    model = FocusBlocks(SMALL).double()
    with torch.no_grad():
        model.intuition.hear.weight.normal_(std=0.3)
        model.awareness[-1].weight.mul_(20)
    return model


def make_text(seed: int) -> torch.Tensor:
    """Return some random letters."""
    return torch.randint(97, 123, (3, 16), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("memory", [True, False])
def test_future_changes_nothing_before(model: FocusBlocks, memory: bool) -> None:
    """Guesses up to a letter must not depend on later letters, thinking or not."""
    model.config = replace(SMALL, memory=memory)
    text, changed = make_text(1), make_text(1)
    changed[:, 8:] = make_text(2)[:, 8:]
    for one, two in zip(model(text)[:8], model(changed)[:8]):
        assert torch.allclose(one.log_probs, two.log_probs, atol=1e-9)
    assert torch.allclose(model.habits(text)[:, :8], model.habits(changed)[:, :8], atol=1e-9)


def test_without_memory_parallel_equals_one_by_one(model: FocusBlocks) -> None:
    """Letters computed together must equal letters computed one at a time from a fresh mind."""
    model.config = replace(SMALL, memory=False)
    text = make_text(3)
    together, context = model(text), model.read(text)
    for place in (0, 7, 15):
        _, alone = model.letter(context, place, model.start(len(text)))
        assert torch.allclose(alone.log_probs, together[place].log_probs, atol=1e-9)


def test_an_unheard_reason_leaves_habits_unchanged() -> None:
    """Before reason is trained, the first guess of thinking is exactly the habit."""
    torch.manual_seed(0)
    model, text = FocusBlocks(replace(SMALL, memory=False)).double(), make_text(4)
    first = torch.stack([letter.log_probs[0] for letter in model(text)], dim=1)
    assert torch.allclose(first, model.habits(text), atol=1e-9)


def test_focus_has_a_fixed_total(model: FocusBlocks) -> None:
    """Focusing on some pairs must take focus from the others, and each tick does one thing."""
    text = make_text(5)
    context, mind = model.read(text), model.start(len(text))
    for place in range(4):
        moved, letter = model.letter(context, place, mind)
        assert torch.allclose(moved.push.mean(-1), torch.ones(3, dtype=torch.double))
        assert set(letter.think.round(decimals=9).unique().tolist()) <= {0.0, 1.0}
        mind = moved


def test_the_answer_reaches_every_block(model: FocusBlocks) -> None:
    """The one loss must train all four blocks."""
    text = make_text(6)
    answer_only_loss(letter_costs(model(text), text)).backward()
    for parts in BLOCKS.values():
        grads = [w.grad for n, w in model.named_parameters() if n.split(".")[0] in parts]
        assert sum(float(g.abs().sum()) for g in grads if g is not None) > 0


def test_habits_do_not_train_reason_or_awareness(model: FocusBlocks) -> None:
    """When intuition learns alone, reason and awareness must not be touched."""
    model.habits(make_text(7)).pow(2).sum().backward()
    for name, weight in model.named_parameters():
        if name.split(".")[0] in ("reason", "awareness") or "hear" in name:
            assert weight.grad is None
