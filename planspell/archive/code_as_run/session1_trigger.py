"""Session 1 (docs/SESSIONS.md): which signal best finds the bytes where extra depth pays? No training.

Choice fixed before running: the decision is made after reading byte t, about byte t+1.
  surprise    = selector's cost on byte t          uncertainty = entropy of its prediction for byte t+1
Selector: 4-layer seed 2. Savings on byte t+1: mean(4-layer s0,s1) - mean(6-layer s0,s1).
Each rule picks exactly the top 20% of dev-B bytes. Capture = share of all dev-B savings in the picked bytes.
Fitted rules use 20 (1-D) or 20x20 (2-D) quantile bins; bin means are learned on dev-A only.
PRIMARY: does surprise add >= 5%?  capture(both fitted) / capture(uncertainty fitted) - 1.
  (Same fitting on both sides, so the extra flexibility of a fit is not credited to surprise.)
95% intervals: 1000 bootstrap resamples of dev-B 512-byte windows, rules held fixed (text noise only, not retraining).
Bytes that open a 512-byte window are dropped (no context, and no surprise in the same window).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import load_split, tag_bytes, CLASSES, RUNS, RESULTS, DEV_SPLIT, CTX

def load(n):
    d = np.load(os.path.join(RUNS, n, "dump.npz")); return d["cost"].astype(np.float64), d["ent"].astype(np.float64)

val = np.asarray(load_split("val")); cls = tag_bytes(val); N = len(val)
c_sel, h_sel = load("B4_s2")
sav = (load("B4_s0")[0] + load("B4_s1")[0]) / 2 - (load("B6_s0")[0] + load("B6_s1")[0]) / 2
tgt = np.arange(2, N)                                   # byte being predicted
tgt = tgt[((tgt - 1) % CTX != 0)]                       # drop window openers
S, U, Y = c_sel[tgt - 1], h_sel[tgt], sav[tgt]
ok = ~(np.isnan(S) | np.isnan(U) | np.isnan(Y)); tgt, S, U, Y = tgt[ok], S[ok], U[ok], Y[ok]
A, B = tgt < DEV_SPLIT, tgt >= DEV_SPLIT

def qbin(x, k=20):
    e = np.quantile(x[A], np.linspace(0, 1, k + 1)[1:-1]); return np.searchsorted(e, x)
def fit(code, n):
    cnt = np.bincount(code[A], minlength=n); tot = np.bincount(code[A], Y[A], minlength=n)
    m = np.where(cnt > 0, tot / np.maximum(cnt, 1), Y[A].mean()); return m[code]
bS, bU = qbin(S), qbin(U)
scores = {"uncertainty": U, "surprise": S, "uncertainty_fitted": fit(bU, 20), "surprise_fitted": fit(bS, 20),
          "both_fitted": fit(bU * 20 + bS, 400)}
rng = np.random.default_rng(0); y = Y[B]; n = len(y); k = int(round(.2 * n)); tie = rng.random(n)
win = ((tgt[B] - 1) // CTX); win = win - win.min(); W = win.max() + 1
tot_w = np.bincount(win, y, minlength=W); picks, pw, res = {}, {}, {}
for nm, s in scores.items():
    o = np.lexsort((tie, -s[B]))[:k]; m = np.zeros(n, bool); m[o] = True; picks[nm] = m
picks["random"] = np.zeros(n, bool); picks["random"][rng.permutation(n)[:k]] = True
for nm, m in picks.items(): pw[nm] = np.bincount(win[m], y[m], minlength=W)
boot = [rng.integers(0, W, W) for _ in range(1000)]
ci = lambda f: [float(v) for v in np.percentile([f(b) for b in boot], [2.5, 97.5])]
for nm, m in picks.items():
    res[nm] = {"capture": float(y[m].sum() / y.sum()), "ci95": ci(lambda b: pw[nm][b].sum() / tot_w[b].sum()),
               "bits_saved_per_picked_byte": float(y[m].mean()),
               "picked_classes": {CLASSES[c]: float(np.mean(cls[tgt[B][m]] == c)) for c in range(len(CLASSES))}}
def adds(a, b): return {"gain": res[a]["capture"] / res[b]["capture"] - 1, "ci95": ci(lambda i: pw[a][i].sum() / pw[b][i].sum() - 1)}
out = {"n_devB": n, "n_picked": k, "mean_savings": float(y.mean()), "rules": res,
       "PRIMARY_surprise_adds": adds("both_fitted", "uncertainty_fitted"),
       "both_vs_raw_uncertainty": adds("both_fitted", "uncertainty"), "corr_surprise_uncertainty": float(np.corrcoef(S[B], U[B])[0, 1]),
       "overlap_surprise_uncertainty": float((picks["surprise"] & picks["uncertainty"]).sum() / k)}
os.makedirs(os.path.join(RESULTS, "..", "session1"), exist_ok=True)
json.dump(out, open(os.path.join(RESULTS, "..", "session1", "trigger.json"), "w"), indent=1)
for nm, r in res.items(): print(f"{nm:20s} capture {r['capture']:.3f} {np.round(r['ci95'],3)}  bits/byte {r['bits_saved_per_picked_byte']:.3f}", {a: round(b, 2) for a, b in r["picked_classes"].items()})
print({a: b for a, b in out.items() if a != "rules"})
