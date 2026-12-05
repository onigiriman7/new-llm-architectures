"""Session 2 checks of the PlanSpell model: no leaks, one-at-a-time use, probabilities, compute."""

from __future__ import annotations

from typing import Callable

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from planspell.awareness import Policy
from planspell.compute_cost import block_flops, byte_cost, mean_units
from planspell.model_config import ATTEND, REASON, SCALARS, ModelConfig
from planspell.planspell_losses import LossWeights, total_loss
from planspell.planspell_model import Output, PlanSpell
from planspell.plain_model import Block
from planspell.thinking import AttendBlock

LENGTH = 48
TOLERANCE = 1e-5
SMALL = ModelConfig(width=32, heads=4, context=LENGTH, trunk_layers=2, plan_width=16, reach=8)
GREEDY = Policy((0.4, 0.3, 0.3), use_awareness=True, price=0.0)


@pytest.fixture(name="model")
def make_model() -> PlanSpell:
    """Return a small model whose awareness makes varied choices."""
    torch.manual_seed(3)
    model = PlanSpell(SMALL).double().eval()
    with torch.no_grad():
        model.awareness.network[-1].bias.copy_(torch.tensor([0.01, 0.02]).double())
        for layer in model.awareness.network:
            if hasattr(layer, "weight"):
                layer.weight.mul_(20)
    return model


def make_text(seed: int) -> torch.Tensor:
    """Return some letters and spaces."""
    generator = torch.Generator().manual_seed(seed)
    letters = torch.randint(97, 110, (2, LENGTH), generator=generator)
    spaces = torch.rand((2, LENGTH), generator=generator) < 0.2
    return torch.where(spaces, torch.full_like(letters, 32), letters)


def run(model: PlanSpell, text: torch.Tensor) -> Output:
    """Run the model with awareness deciding."""
    with torch.no_grad():
        return model(text, GREEDY)


def test_choices_are_varied(model: PlanSpell) -> None:
    """The other tests would be empty if nothing were ever chosen."""
    actions = torch.stack([tick.action for tick in run(model, make_text(0)).ticks])
    assert {0, 1, 2} <= set(actions.unique().tolist())


@pytest.mark.parametrize("position", [0, 5, 20, LENGTH - 2])
def test_future_changes_nothing_before(model: PlanSpell, position: int) -> None:
    """Outputs, choices and plans up to a byte must not depend on later bytes."""
    text, changed = make_text(1), make_text(1)
    changed[:, position + 1 :] = make_text(2)[:, position + 1 :]
    assert not torch.equal(text, changed)
    first, second = run(model, text), run(model, changed)
    keep = slice(None, position + 1)
    assert torch.allclose(first.logits[:, keep], second.logits[:, keep], atol=TOLERANCE)
    for one, two in zip(first.ticks, second.ticks):
        assert torch.equal(one.action[:, keep], two.action[:, keep])
    assert torch.allclose(first.plans.curve[:, keep], second.plans.curve[:, keep], atol=TOLERANCE)


def test_one_byte_at_a_time_matches_parallel(model: PlanSpell) -> None:
    """A decoder that only ever has the past must compute the same thing."""
    text = make_text(4)
    whole = run(model, text)
    for length in range(1, LENGTH + 1):
        part = run(model, text[:, :length])
        expected = whole.logits[:, length - 1]
        assert torch.allclose(part.logits[:, -1], expected, atol=TOLERANCE)
        for one, two in zip(part.ticks, whole.ticks):
            assert torch.equal(one.action[:, -1], two.action[:, length - 1])


def test_probabilities_are_valid(model: PlanSpell) -> None:
    """Every guess adds up to one."""
    output = run(model, make_text(5))
    for guess in output.guesses:
        total = guess.with_plan.sum(-1)
        assert torch.allclose(total, torch.ones_like(total), atol=TOLERANCE)


def test_reading_finds_the_latest_plan(model: PlanSpell) -> None:
    """A plan serves the bytes after it until it expires or is replaced."""
    output = run(model, make_text(6))
    written = output.reading.written_at
    assert bool((written <= torch.arange(LENGTH)).all())
    assert bool((output.reading.age >= 0).all())


def test_training_step_reaches_every_part() -> None:
    """The losses send gradients to every part of the model, and nothing is missing."""
    torch.manual_seed(0)
    model = PlanSpell(SMALL)
    model.unigram = torch.full((256,), -5.5)
    output = model(make_text(7), Policy((0.4, 0.3, 0.3)))
    total_loss(model, output, make_text(7), LossWeights(), 2).total.backward()
    silent = [n for n, w in model.named_parameters() if w.grad is None and "pos" not in n]
    assert silent == []


def test_awareness_does_not_change_other_parts() -> None:
    """The awareness loss must not send gradients into the trunk or the plans."""
    torch.manual_seed(0)
    model = PlanSpell(SMALL)
    output = model(make_text(8), Policy((0.4, 0.3, 0.3)))
    from_awareness = sum(tick.values.sum() for tick in output.ticks)
    grads = torch.autograd.grad(from_awareness, [model.trunk[0].qkv.weight], allow_unused=True)
    assert grads[0] is None or float(grads[0].abs().max()) == 0.0


def count_flops(work: Callable[[], object]) -> float:
    """Return the compute of some work, measured independently of our formulas."""
    with FlopCounterMode(display=False) as counter:
        work()
    return float(counter.get_total_flops())


def test_block_compute_matches_a_count() -> None:
    """One block's cost equals its layers plus causal attention (half of full attention)."""
    config = ModelConfig()
    context, width = config.context, config.width
    block, attend = Block(width, config.heads), AttendBlock(config)
    text = torch.zeros(1, context, width)
    layers = count_flops(lambda: block(text)) / context  # leaves out the attention kernel
    queries = torch.zeros(config.heads, context, width // config.heads)
    scores = torch.zeros(config.heads, context, context)
    kernel = count_flops(lambda: queries @ queries.transpose(1, 2)) + count_flops(
        lambda: scores @ queries
    )
    assert layers + kernel / context / 2 == pytest.approx(block_flops(config))
    signals = torch.zeros(1, context, SCALARS)
    extra = count_flops(lambda: attend(text, signals)) / context - layers
    assert extra == pytest.approx(2 * SCALARS * width)


def test_compute_is_a_sum_of_parts() -> None:
    """The average units equal the base plus the work chosen."""
    config = ModelConfig()
    cost = byte_cost(config)
    bare = mean_units(config, {ATTEND: 0.0, REASON: 0.0})
    both = mean_units(config, {ATTEND: 0.5, REASON: 0.25})
    assert both - bare == pytest.approx(0.5 * cost.attend + 0.25 * cost.reason)
    assert cost.base > config.trunk_layers + 1
