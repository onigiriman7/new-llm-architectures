"""Session 1 driver: learning-rate sweep, then the plain baselines B4 x3, B5 x3, B6 x2.

LR rule (fixed before running): 4-layer model, seed 100, full 20M bytes, learning rates 1e-3, 2e-3, 4e-3.
Pick the lowest dev-A BPC. If the best is at an edge, add one more value beyond that edge and pick again.
The chosen learning rate is used for every depth.
"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import RUNS, RESULTS

PY = sys.executable


def run(layers, seed, lr, name, dump=True):
    res = os.path.join(RUNS, name, "result.json")
    if os.path.exists(res):
        return json.load(open(res))
    cmd = [PY, "-I", os.path.join(HERE, "train.py"), "--layers", str(layers), "--seed", str(seed),
           "--lr", str(lr), "--name", name] + ([] if dump else ["--no-dump"])
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return json.load(open(res))


def main():
    os.makedirs(RESULTS, exist_ok=True)
    sweep = {}
    for lr in [1e-3, 2e-3, 4e-3]:
        sweep[lr] = run(4, 100, lr, f"lr_L4_{lr:g}", dump=False)["devA_bpc"]
    best = min(sweep, key=sweep.get)
    lrs = sorted(sweep)
    if best == lrs[0]:
        sweep[lrs[0] / 2] = run(4, 100, lrs[0] / 2, f"lr_L4_{lrs[0] / 2:g}", dump=False)["devA_bpc"]
    elif best == lrs[-1]:
        sweep[lrs[-1] * 2] = run(4, 100, lrs[-1] * 2, f"lr_L4_{lrs[-1] * 2:g}", dump=False)["devA_bpc"]
    best = min(sweep, key=sweep.get)
    json.dump({"sweep_devA_bpc": {str(k): v for k, v in sorted(sweep.items())}, "chosen_lr": best},
              open(os.path.join(RESULTS, "lr_sweep.json"), "w"), indent=1)
    print("LR sweep:", sweep, "chosen:", best, flush=True)

    for layers, seeds in [(4, [0, 1, 2]), (5, [0, 1, 2]), (6, [0, 1])]:
        for s in seeds:
            run(layers, s, best, f"B{layers}_s{s}")
    print("SESSION 1 RUNS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
