"""EXPLORATORY, written after seeing session 1's result. (1) Is surprise only a proxy for position in the word?
(2) Does the 10% hold with another selector seed? (3) Which uncertainty range has the savings?"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import load_split, spacelike, RUNS, RESULTS, DEV_SPLIT, CTX
val = np.asarray(load_split("val")); N = len(val); sl = spacelike(val)
load = lambda n: [np.load(os.path.join(RUNS, n, "dump.npz"))[k].astype(np.float64) for k in ("cost", "ent")]
D = {n: load(n) for n in ["B4_s0", "B4_s1", "B4_s2", "B6_s0", "B6_s1"]}
last_sl = np.maximum.accumulate(np.where(sl, np.arange(N), -1)); pos = np.minimum(np.arange(N) - last_sl, 8)  # at t: 0 = space-like
out = {}
for sel in ["B4_s0", "B4_s1", "B4_s2"]:
    oth = [n for n in ["B4_s0", "B4_s1", "B4_s2"] if n != sel]
    sav = (D[oth[0]][0] + D[oth[1]][0]) / 2 - (D["B6_s0"][0] + D["B6_s1"][0]) / 2
    tgt = np.arange(2, N); tgt = tgt[(tgt - 1) % CTX != 0]
    S, U, Y, P = D[sel][0][tgt - 1], D[sel][1][tgt], sav[tgt], pos[tgt - 1]
    ok = ~(np.isnan(S) | np.isnan(U) | np.isnan(Y)); tgt, S, U, Y, P = tgt[ok], S[ok], U[ok], Y[ok], P[ok]
    A, B = tgt < DEV_SPLIT, tgt >= DEV_SPLIT
    q = lambda x: np.searchsorted(np.quantile(x[A], np.linspace(0, 1, 21)[1:-1]), x)
    bU, bS = q(U), q(S)
    def cap(code):
        n = code.max() + 1; c = np.bincount(code[A], minlength=n); t = np.bincount(code[A], Y[A], minlength=n)
        s = np.where(c > 0, t / np.maximum(c, 1), Y[A].mean())[code][B]; k = int(round(.2 * B.sum()))
        o = np.lexsort((np.random.default_rng(0).random(B.sum()), -s))[:k]; return Y[B][o].sum() / Y[B].sum()
    r = {"U": cap(bU), "U+S": cap(bU * 20 + bS), "U+pos": cap(bU * 9 + P), "U+pos+S": cap((bU * 9 + P) * 20 + bS)}
    r["S adds to U"] = r["U+S"] / r["U"] - 1; r["S adds to U+pos"] = r["U+pos+S"] / r["U+pos"] - 1
    r["savings_by_uncertainty_vigintile"] = [round(float(Y[B][bU[B] == i].mean()), 3) for i in range(20)]
    out[sel] = {a: (b if isinstance(b, list) else float(b)) for a, b in r.items()}
    print(sel, {a: (b if isinstance(b, list) else round(float(b), 3)) for a, b in r.items()})
json.dump(out, open(os.path.join(RESULTS, "..", "session1", "followup.json"), "w"), indent=1)
