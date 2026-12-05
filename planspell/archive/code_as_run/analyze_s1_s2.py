"""Sessions 1 and 2: analysis of the plain-baseline dumps (no training).

All reported numbers use dev-B (the last 2.5M validation bytes).

Session 1, Bet 1: savings(t) = cost_4layer(t) - cost_6layer(t), each the mean over that depth's seeds.
  Primary number: (share of all savings on word1 bytes) / (share of bytes that are word1).
  Yes >= 1.5, Weak 1.2-1.5, No < 1.2  (first_test.md, section 9).

Session 2, Bet 2: candidate sites are mid-word bytes (not space-like). A site t serves bytes t+1 .. the next
  space-like byte (inclusive), i.e. the rest of the word. Choose 5% of candidate sites three ways:
    surprise    = small model's cost on byte t (it has seen t: realized surprise)
    uncertainty = entropy of the small model's prediction for byte t (before seeing it)
    random      = uniform (mean of 20 draws)
  Score = total savings on the union of served bytes (each byte counted once).
  Yes: surprise >= 1.5 x random AND >= 1.1 x uncertainty. Partly: beats random only. No: does not beat random.
  Also: surprise savings per byte of text; < 0.01 bits/byte means Session 4 is skipped.
  To avoid selection bias, sites are chosen with small-model seed 2 and savings are measured with the
  other seeds (4-layer seeds 0,1 minus 6-layer seeds 0,1). A same-seed version is reported for reference.
  Exploratory extra trigger: BLT-next = entropy of the prediction for byte t+1.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import load_split, tag_bytes, spacelike, CLASSES, RUNS, RESULTS, DEV_SPLIT


def load(name):
    d = np.load(os.path.join(RUNS, name, "dump.npz"))
    return d["cost"], d["ent"]


def mean_of(names):
    cs, hs = zip(*(load(n) for n in names))
    return np.mean(cs, axis=0), np.mean(hs, axis=0)


def session1(c4, c6, cls, valid):
    sav = c4 - c6
    out = {"total_savings_bits_per_byte": float(sav[valid].mean()),
           "bpc_small": float(c4[valid].mean()), "bpc_big": float(c6[valid].mean()), "classes": {}}
    tot_sav, n = sav[valid].sum(), valid.sum()
    for k, name in enumerate(CLASSES):
        m = valid & (cls == k)
        out["classes"][name] = {
            "byte_share": float(m.sum() / n),
            "savings_share": float(sav[m].sum() / tot_sav),
            "ratio": float((sav[m].sum() / tot_sav) / (m.sum() / n)),
            "small_bits_per_byte": float(c4[m].mean()),
            "big_bits_per_byte": float(c6[m].mean()),
            "savings_bits_per_byte": float(sav[m].mean()),
        }
    r = out["classes"]["word1"]["ratio"]
    out["primary_ratio_word1"] = r
    out["answer"] = "Yes" if r >= 1.5 else ("Weak" if r >= 1.2 else "No")
    return out


def next_spacelike(sl):
    """nxt[i] = smallest j >= i with sl[j] (len(sl) if none)."""
    idx = np.where(sl, np.arange(len(sl)), len(sl))
    return np.minimum.accumulate(idx[::-1])[::-1]


def served_savings(sites, nxt, sav, n):
    diff = np.zeros(n + 1, dtype=np.int32)
    np.add.at(diff, sites + 1, 1)
    np.add.at(diff, np.minimum(nxt[sites], n - 1) + 1, -1)
    mask = np.cumsum(diff[:n]) > 0
    return float(np.nansum(sav[mask])), int(mask.sum())


def session2(score_c, score_h, score_hnext, sav, cand, nxt, n_text, rng):
    sites_all = np.flatnonzero(cand)
    k = int(round(0.05 * len(sites_all)))
    res = {"n_candidates": int(len(sites_all)), "n_sites": k}
    n = len(sav)

    def top(score):
        s = score[sites_all]
        return sites_all[np.argsort(-s, kind="stable")[:k]]

    for name, score in [("surprise", score_c), ("uncertainty", score_h), ("blt_next", score_hnext)]:
        tot, nb = served_savings(top(score), nxt, sav, n)
        res[name] = {"savings_bits": tot, "served_bytes": nb, "savings_per_served_byte": tot / nb}
    rand = [served_savings(rng.choice(sites_all, k, replace=False), nxt, sav, n) for _ in range(20)]
    res["random"] = {"savings_bits": float(np.mean([r[0] for r in rand])),
                     "savings_bits_sd": float(np.std([r[0] for r in rand])),
                     "served_bytes": float(np.mean([r[1] for r in rand]))}
    res["random"]["savings_per_served_byte"] = res["random"]["savings_bits"] / res["random"]["served_bytes"]
    s, u, r = res["surprise"]["savings_bits"], res["uncertainty"]["savings_bits"], res["random"]["savings_bits"]
    res["surprise_over_random"] = s / r
    res["surprise_over_uncertainty"] = s / u
    res["surprise_savings_bits_per_text_byte"] = s / n_text
    if s >= 1.5 * r and s >= 1.1 * u:
        res["answer"] = "Yes"
    elif s >= 1.5 * r:
        res["answer"] = "Partly"
    else:
        res["answer"] = "No"
    res["session4_powered"] = res["surprise_savings_bits_per_text_byte"] >= 0.01
    return res


def main():
    val = np.asarray(load_split("val"))
    cls = tag_bytes(val)
    sl = spacelike(val)
    B = slice(DEV_SPLIT, len(val))
    names4, names6 = ["B4_s0", "B4_s1", "B4_s2"], ["B6_s0", "B6_s1"]
    c4, h4 = mean_of(names4)
    c6, _ = mean_of(names6)
    c5, _ = mean_of(["B5_s0", "B5_s1", "B5_s2"])
    report = {"dev": "dev-B", "models": {}}
    for nm in names4 + ["B5_s0", "B5_s1", "B5_s2"] + names6:
        c, _ = load(nm)
        report["models"][nm] = float(np.nanmean(c[B]))

    # ---- Session 1
    vB = np.zeros(len(val), bool); vB[B] = True
    valid = vB & ~np.isnan(c4) & ~np.isnan(c6)
    report["session1"] = session1(c4, c6, cls, valid)
    report["session1_robustness"] = {
        "pair_s0": session1(load("B4_s0")[0], load("B6_s0")[0], cls, valid)["primary_ratio_word1"],
        "pair_s1": session1(load("B4_s1")[0], load("B6_s1")[0], cls, valid)["primary_ratio_word1"],
        "step_4_to_5": session1(c4, c5, cls, valid)["primary_ratio_word1"],
        "step_5_to_6": session1(c5, c6, cls, valid)["primary_ratio_word1"],
    }

    # ---- Session 2
    nxt = next_spacelike(sl)
    n_text = int(valid.sum())
    c4_sel, h4_sel = load("B4_s2")
    c4_ind = np.mean([load("B4_s0")[0], load("B4_s1")[0]], axis=0)
    sav_ind = np.where(valid, c4_ind - c6, np.nan)
    h_next = np.concatenate([h4_sel[1:], [np.nan]])
    cand = valid & ~sl & ~np.isnan(c4_sel) & ~np.isnan(h4_sel) & ~np.isnan(h_next)
    cand[nxt >= len(val) - 1] = False
    rng = np.random.default_rng(0)
    report["session2"] = session2(c4_sel, h4_sel, h_next, sav_ind, cand, nxt, n_text, rng)
    # reference: same seeds for selection and savings (biased toward surprise; not used for the answer)
    sav_all = np.where(valid, c4 - c6, np.nan)
    h4n = np.concatenate([h4[1:], [np.nan]])
    cand2 = cand & ~np.isnan(h4n)
    report["session2_same_seed_reference"] = session2(c4, h4, h4n, sav_all, cand2, nxt, n_text,
                                                      np.random.default_rng(0))
    # where the surprise sites are, by class
    sites_all = np.flatnonzero(cand)
    k = report["session2"]["n_sites"]
    top_s = sites_all[np.argsort(-c4_sel[sites_all], kind="stable")[:k]]
    top_u = sites_all[np.argsort(-h4_sel[sites_all], kind="stable")[:k]]
    report["session2_site_classes"] = {
        nm: {CLASSES[c]: float(np.mean(cls[s] == c)) for c in range(len(CLASSES))}
        for nm, s in [("surprise", top_s), ("uncertainty", top_u)]}
    report["session2_site_overlap_surprise_uncertainty"] = float(len(np.intersect1d(top_s, top_u)) / k)

    os.makedirs(RESULTS, exist_ok=True)
    json.dump(report, open(os.path.join(RESULTS, "session1_2_analysis.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
