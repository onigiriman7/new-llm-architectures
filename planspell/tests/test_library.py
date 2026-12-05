"""Fast tests of the shared library."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from planspell.byte_classes import CLASSES, classify_bytes, is_spacelike
from planspell.dataset import load_split
from planspell.plain_model import PlainTransformer
from planspell.training import TrainingConfig, learning_rate
from sessions.session_0_depth.analyze import find_next_spacelike, served_savings

CONTEXT = 64


def test_future_bytes_never_change_earlier_outputs() -> None:
    """A leak would make every compression number worthless."""
    torch.manual_seed(0)
    model = PlainTransformer(4, CONTEXT).eval()
    text = torch.randint(0, 256, (2, CONTEXT))
    with torch.no_grad():
        before = model(text)
        for position in (0, 1, 30, CONTEXT - 2):
            changed = text.clone()
            changed[:, position + 1 :] = (changed[:, position + 1 :] + 1) % 256
            after = model(changed)
            assert torch.equal(after[:, : position + 1], before[:, : position + 1])
            assert not torch.equal(after[:, position + 1 :], before[:, position + 1 :])


def test_test_split_cannot_be_loaded() -> None:
    """The test set is for the last session only."""
    with pytest.raises(ValueError, match="only 'train' and 'val'"):
        load_split("test")


def test_byte_classes() -> None:
    """Check each class on a hand-written line."""
    text = np.frombuffer(b"The <b>cat</b> &amp; 42 caf\xc3\xa9s.", dtype=np.uint8)
    names = [CLASSES[index] for index in classify_bytes(text)]
    assert names[:3] == ["word1", "word_later", "word_later"]
    assert set(names[4:7]) == {"markup"} and names[7] == "word1"
    assert names[21:23] == ["digit", "digit"]
    assert names[27:29] == ["nonascii", "nonascii"] and names[-1] == "space_punct"


def test_served_savings_count_each_byte_once() -> None:
    """Two sites in one word must not count its ending twice."""
    text = np.frombuffer(b"the cat sat", dtype=np.uint8)
    ends = find_next_spacelike(is_spacelike(text))
    saved = np.arange(len(text), dtype=float)
    assert served_savings(np.array([4]), ends, saved) == (18.0, 3)
    assert served_savings(np.array([4, 5]), ends, saved) == (18.0, 3)


def test_learning_rate_warms_up_and_decays() -> None:
    """Check the ends of the schedule."""
    config = TrainingConfig("unused", 4, 0, 1e-3)
    assert learning_rate(config, 99) == pytest.approx(1e-3)
    assert learning_rate(config, config.steps()) == pytest.approx(1e-4)
