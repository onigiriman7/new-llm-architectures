"""Give every byte one class, such as first letter of a word or markup.

Priority: markup, then non-ASCII, then digit, then letters, then space and punctuation.
"""

from __future__ import annotations

import numpy as np

CLASSES = ["word1", "word_later", "space_punct", "markup", "digit", "nonascii"]
MAX_TAG_BYTES = 2000
MAX_ENTITY_BYTES = 9


def is_letter(text: np.ndarray) -> np.ndarray:
    """Mark ASCII letters."""
    return ((text >= 65) & (text <= 90)) | ((text >= 97) & (text <= 122))


def is_digit(text: np.ndarray) -> np.ndarray:
    """Mark ASCII digits."""
    return (text >= 48) & (text <= 57)


def is_spacelike(text: np.ndarray) -> np.ndarray:
    """Mark bytes that end a word (SpaceByte's rule)."""
    continuation = (text >= 0x80) & (text <= 0xBF)
    return ~(is_letter(text) | is_digit(text) | continuation)


def _mark_tags(text: np.ndarray, mask: np.ndarray) -> None:
    """Mark <...> tags in place, brackets included."""
    closers = np.flatnonzero(text == ord(">"))
    for start in np.flatnonzero(text == ord("<")):
        position = int(np.searchsorted(closers, start))
        if position < len(closers) and closers[position] - start < MAX_TAG_BYTES:
            mask[start : closers[position] + 1] = True


def _mark_entities(text: np.ndarray, mask: np.ndarray) -> None:
    """Mark &name; and &#123; entities in place."""
    for start in np.flatnonzero(text == ord("&")):
        after = text[start + 1 : start + 1 + MAX_ENTITY_BYTES]
        ends = np.flatnonzero(after == ord(";"))
        if len(ends) == 0 or ends[0] == 0:
            continue
        name = after[: ends[0]]
        if np.all(is_letter(name) | is_digit(name) | (name == ord("#"))):
            mask[start : start + 2 + ends[0]] = True


def is_markup(text: np.ndarray) -> np.ndarray:
    """Mark bytes inside XML tags and entities."""
    mask = np.zeros(len(text), dtype=bool)
    _mark_tags(text, mask)
    _mark_entities(text, mask)
    return mask


def classify_bytes(text: np.ndarray) -> np.ndarray:
    """Return the index into CLASSES for every byte."""
    after_space = np.concatenate([[True], is_spacelike(text)[:-1]])
    letter = is_letter(text)
    classes = np.full(len(text), CLASSES.index("space_punct"), dtype=np.int8)
    classes[letter & after_space] = CLASSES.index("word1")
    classes[letter & ~after_space] = CLASSES.index("word_later")
    classes[is_digit(text)] = CLASSES.index("digit")
    classes[text >= 0x80] = CLASSES.index("nonascii")
    classes[is_markup(text)] = CLASSES.index("markup")
    return classes
