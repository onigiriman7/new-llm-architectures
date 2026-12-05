"""Shared paths, data splits and the byte tagger for the PlanSpell first test.

enwik8 split (standard): first 90M bytes train, next 5M validation, last 5M test.
Validation is halved: dev-A = first 2.5M validation bytes (for fitting thresholds),
dev-B = last 2.5M (every reported number). The test split is never loaded here.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "enwik8")
RUNS = os.path.join(ROOT, "runs")
RESULTS = os.path.join(ROOT, "results", "first_test")

N_TRAIN, N_VAL = 90_000_000, 5_000_000
DEV_SPLIT = 2_500_000  # index inside validation where dev-B starts
CTX = 512


def load_split(name):
    data = np.memmap(RAW, dtype=np.uint8, mode="r")
    assert len(data) == 100_000_000, "enwik8 must be exactly 1e8 bytes"
    if name == "train":
        return data[:N_TRAIN]
    if name == "val":
        return data[N_TRAIN:N_TRAIN + N_VAL]
    raise ValueError("only train and val are used in sessions 1 and 2")


# ---------------------------------------------------------------- byte tagger
# Classes are exclusive. Priority: markup > nonascii > digit > word1 / word_later > space_punct.
CLASSES = ["word1", "word_later", "space_punct", "markup", "digit", "nonascii"]


def spacelike(x):
    """SpaceByte rule: not an ASCII letter or digit and not a UTF-8 continuation byte."""
    x = np.asarray(x)
    alnum = ((x >= 48) & (x <= 57)) | ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122))
    cont = (x >= 0x80) & (x <= 0xBF)
    return ~(alnum | cont)


def markup_mask(x):
    """Bytes inside an XML tag <...> (brackets included) or an entity &name; / &#123;."""
    x = np.asarray(x)
    m = np.zeros(len(x), dtype=bool)
    lt = np.flatnonzero(x == ord("<"))
    gt = np.flatnonzero(x == ord(">"))
    j = 0
    for i in lt:  # pair each '<' with the next '>' (tags in enwik8 never nest)
        while j < len(gt) and gt[j] < i:
            j += 1
        if j < len(gt) and gt[j] - i < 2000:
            m[i:gt[j] + 1] = True
    amp = np.flatnonzero(x == ord("&"))
    for i in amp:
        seg = x[i + 1:i + 10]
        semi = np.flatnonzero(seg == ord(";"))
        if len(semi):
            body = seg[:semi[0]]
            ok = all((48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b == ord("#") for b in body)
            if ok and len(body):
                m[i:i + 2 + semi[0]] = True
    return m


def tag_bytes(x):
    """Return an int8 array of class ids (index into CLASSES) for every byte."""
    x = np.asarray(x)
    sl = spacelike(x)
    prev_sl = np.concatenate([[True], sl[:-1]])
    letter = ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122))
    digit = (x >= 48) & (x <= 57)
    cls = np.full(len(x), CLASSES.index("space_punct"), dtype=np.int8)
    cls[letter & prev_sl] = CLASSES.index("word1")
    cls[letter & ~prev_sl] = CLASSES.index("word_later")
    cls[digit] = CLASSES.index("digit")
    cls[x >= 0x80] = CLASSES.index("nonascii")
    cls[markup_mask(x)] = CLASSES.index("markup")
    return cls
