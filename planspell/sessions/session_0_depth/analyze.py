"""Session 0 analysis: where does extra depth pay, and do surprises point to it? No training.

Part 1 asks which byte classes get the savings (4-layer cost minus 6-layer cost).
Part 2 picks 5% of mid-word bytes by surprise, by uncertainty, or at random, and adds up the
savings on the rest of each word. Sites come from 4-layer seed 2 and savings from the other seeds,
so one model's slip cannot inflate the result. Every number is from dev-B. The limits were fixed in
advance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from planspell.byte_classes import CLASSES, classify_bytes, is_spacelike
from planspell.dataset import DEV_B_START, load_split
from planspell.paths import SESSION_0_RESULTS
from planspell.run_files import ByteScores, load_scores, write_json

FOUR = ["B4_s0", "B4_s1", "B4_s2"]
FIVE = ["B5_s0", "B5_s1", "B5_s2"]
SIX = ["B6_s0", "B6_s1"]
SELECTOR = "B4_s2"
YES_RATIO, WEAK_RATIO = 1.5, 1.2
SITE_SHARE = 0.05
RANDOM_DRAWS = 20
BEATS_RANDOM, BEATS_UNCERTAINTY = 1.5, 1.1
SMALLEST_USEFUL_GAIN = 0.01


@dataclass
class Text:
    """The validation bytes and what the analysis needs to know about them."""

    classes: np.ndarray
    spacelike: np.ndarray
    next_spacelike: np.ndarray
    scored: np.ndarray


@dataclass
class Signals:
    """What each trigger looks at, one value per byte."""

    surprise: np.ndarray
    uncertainty: np.ndarray
    blt_next: np.ndarray


def mean_scores(runs: list[str]) -> ByteScores:
    """Average the per-byte scores of several runs."""
    loaded = [load_scores(run) for run in runs]
    cost = np.mean([scores.cost for scores in loaded], axis=0)
    return ByteScores(cost, np.mean([scores.entropy for scores in loaded], axis=0))


def find_next_spacelike(spacelike: np.ndarray) -> np.ndarray:
    """Return, for each byte, the first space-like byte at or after it."""
    places = np.where(spacelike, np.arange(len(spacelike)), len(spacelike))
    return np.minimum.accumulate(places[::-1])[::-1]


def savings_by_class(small: np.ndarray, big: np.ndarray, text: Text) -> dict[str, Any]:
    """Compare each class's share of the savings with its share of the text."""
    saved, scored = small - big, text.scored
    total, count = saved[scored].sum(), scored.sum()
    table: dict[str, Any] = {}
    for index, name in enumerate(CLASSES):
        chosen = scored & (text.classes == index)
        byte_share, savings_share = chosen.sum() / count, saved[chosen].sum() / total
        table[name] = {
            "byte_share": float(byte_share),
            "savings_share": float(savings_share),
            "ratio": float(savings_share / byte_share),
            "small_bits_per_byte": float(small[chosen].mean()),
            "big_bits_per_byte": float(big[chosen].mean()),
            "savings_bits_per_byte": float(saved[chosen].mean()),
        }
    ratio = table["word1"]["ratio"]
    return {
        "total_savings_bits_per_byte": float(saved[scored].mean()),
        "bpc_small": float(small[scored].mean()),
        "bpc_big": float(big[scored].mean()),
        "classes": table,
        "primary_ratio_word1": ratio,
        "answer": "Yes" if ratio >= YES_RATIO else ("Weak" if ratio >= WEAK_RATIO else "No"),
    }


def served_savings(sites: np.ndarray, ends: np.ndarray, saved: np.ndarray) -> tuple[float, int]:
    """Add up the savings from each site to the end of its word, counting each byte once."""
    size = len(saved)
    edges = np.zeros(size + 1, dtype=np.int32)
    np.add.at(edges, sites + 1, 1)
    np.add.at(edges, np.minimum(ends[sites], size - 1) + 1, -1)
    served = np.cumsum(edges[:size]) > 0
    return float(np.nansum(saved[served])), int(served.sum())


def top_sites(values: np.ndarray, sites: np.ndarray, count: int) -> np.ndarray:
    """Return the sites with the largest values."""
    return sites[np.argsort(-values[sites], kind="stable")[:count]]


def random_savings(
    sites: np.ndarray, count: int, ends: np.ndarray, saved: np.ndarray
) -> dict[str, float]:
    """Average the savings of several random choices of sites."""
    rng = np.random.default_rng(0)
    draws = [
        served_savings(rng.choice(sites, count, replace=False), ends, saved)
        for _ in range(RANDOM_DRAWS)
    ]
    bits, served = np.mean([draw[0] for draw in draws]), np.mean([draw[1] for draw in draws])
    return {
        "savings_bits": float(bits),
        "savings_bits_sd": float(np.std([draw[0] for draw in draws])),
        "served_bytes": float(served),
        "savings_per_served_byte": float(bits) / float(served),
    }


def compare_triggers(
    signals: Signals, saved: np.ndarray, candidates: np.ndarray, text: Text
) -> dict[str, Any]:
    """Compare the triggers and apply the rule fixed in advance."""
    sites = np.flatnonzero(candidates)
    count = int(round(SITE_SHARE * len(sites)))
    result: dict[str, Any] = {"n_candidates": len(sites), "n_sites": count}
    for name in ("surprise", "uncertainty", "blt_next"):
        chosen = top_sites(getattr(signals, name), sites, count)
        bits, served = served_savings(chosen, text.next_spacelike, saved)
        result[name] = {
            "savings_bits": bits,
            "served_bytes": served,
            "savings_per_served_byte": bits / served,
        }
    result["random"] = random_savings(sites, count, text.next_spacelike, saved)
    surprise, uncertainty, random = (
        result[name]["savings_bits"] for name in ("surprise", "uncertainty", "random")
    )
    per_byte = surprise / int(text.scored.sum())
    beats_random = surprise >= BEATS_RANDOM * random
    beats_both = beats_random and surprise >= BEATS_UNCERTAINTY * uncertainty
    result["surprise_over_random"] = surprise / random
    result["surprise_over_uncertainty"] = surprise / uncertainty
    result["surprise_savings_bits_per_text_byte"] = per_byte
    result["answer"] = "Yes" if beats_both else ("Partly" if beats_random else "No")
    result["session4_powered"] = per_byte >= SMALLEST_USEFUL_GAIN
    return result


def make_signals(scores: ByteScores) -> Signals:
    """Build the trigger signals from one model's scores."""
    upcoming = np.concatenate([scores.entropy[1:], [np.nan]])
    return Signals(scores.cost, scores.entropy, upcoming)


def site_classes(sites: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """Return the share of each byte class among the sites."""
    return {name: float(np.mean(classes[sites] == i)) for i, name in enumerate(CLASSES)}


def load_text(scored: np.ndarray) -> Text:
    """Load the validation text and keep only scored dev-B bytes."""
    validation = np.asarray(load_split("val"))
    spacelike = is_spacelike(validation)
    in_dev_b = np.arange(len(validation)) >= DEV_B_START
    ends = find_next_spacelike(spacelike)
    return Text(classify_bytes(validation), spacelike, ends, in_dev_b & scored)


def depth_report(four: ByteScores, six: ByteScores, text: Text) -> dict[str, Any]:
    """Run part 1 and its robustness checks."""
    five = mean_scores(FIVE)
    pairs = {
        f"pair_s{seed}": (load_scores(f"B4_s{seed}"), load_scores(f"B6_s{seed}")) for seed in (0, 1)
    }
    pairs["step_4_to_5"], pairs["step_5_to_6"] = (four, five), (five, six)
    robustness = {
        name: savings_by_class(small.cost, big.cost, text)["primary_ratio_word1"]
        for name, (small, big) in pairs.items()
    }
    main_result = savings_by_class(four.cost, six.cost, text)
    return {"session1": main_result, "session1_robustness": robustness}


def trigger_report(four: ByteScores, six: ByteScores, text: Text) -> dict[str, Any]:
    """Run part 2, the biased same-seed version, and the site descriptions."""
    selector = load_scores(SELECTOR)
    chooser, biased = make_signals(selector), make_signals(four)
    parts = (chooser.surprise, chooser.uncertainty, chooser.blt_next)
    known = ~np.any([np.isnan(part) for part in parts], axis=0)
    candidates = text.scored & ~text.spacelike & known
    candidates[text.next_spacelike >= len(candidates) - 1] = False
    others = np.mean([load_scores(run).cost for run in FOUR if run != SELECTOR], axis=0)
    independent = np.where(text.scored, others - six.cost, np.nan)
    same_seed = np.where(text.scored, four.cost - six.cost, np.nan)
    result = compare_triggers(chooser, independent, candidates, text)
    reference = compare_triggers(biased, same_seed, candidates & ~np.isnan(biased.blt_next), text)
    sites = np.flatnonzero(candidates)
    surprising = top_sites(chooser.surprise, sites, result["n_sites"])
    uncertain = top_sites(chooser.uncertainty, sites, result["n_sites"])
    overlap = len(np.intersect1d(surprising, uncertain)) / result["n_sites"]
    return {
        "session2": result,
        "session2_same_seed_reference": reference,
        "session2_site_classes": {
            "surprise": site_classes(surprising, text.classes),
            "uncertainty": site_classes(uncertain, text.classes),
        },
        "session2_site_overlap_surprise_uncertainty": float(overlap),
    }


def build_report() -> dict[str, Any]:
    """Return every number of session 0."""
    four, six = mean_scores(FOUR), mean_scores(SIX)
    text = load_text(~np.isnan(four.cost) & ~np.isnan(six.cost))
    runs = FOUR + FIVE + SIX
    models = {run: float(np.nanmean(load_scores(run).cost[DEV_B_START:])) for run in runs}
    report: dict[str, Any] = {"dev": "dev-B", "models": models}
    report.update(depth_report(four, six, text))
    report.update(trigger_report(four, six, text))
    return report


def main() -> None:
    """Write the analysis file."""
    write_json(SESSION_0_RESULTS / "analysis.json", build_report())
