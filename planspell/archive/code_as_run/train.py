"""Train one plain baseline and dump per-byte costs on validation.

Usage: python -I src/train.py --layers 4 --seed 0 --lr 2e-3 --name B4_s0 [--bytes 20000000]
Writes runs/<name>/: log.jsonl, curve.json, model.pt, dump.npz (cost and entropy, bits, per val byte).
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from common import load_split, RUNS, CTX, N_VAL, DEV_SPLIT
from model import PlainGPT, flops_per_byte

LN2 = math.log(2)


def get_batch(data, rng, batch, device):
    ix = rng.integers(0, len(data) - CTX - 1, size=batch)
    xy = np.stack([np.asarray(data[i:i + CTX + 1]) for i in ix]).astype(np.int64)
    xy = torch.from_numpy(xy).to(device)
    return xy[:, :-1], xy[:, 1:]


@torch.no_grad()
def evaluate(model, val, device, start=0, stop=None, batch=32, dump=False):
    """Non-overlapping 512-byte windows; window w predicts bytes w*512+1 .. w*512+512.
    Returns mean bits per predicted byte, and optionally full arrays (NaN where not predicted)."""
    model.eval()
    stop = len(val) - 1 if stop is None else stop
    starts = np.arange(start, stop - CTX, CTX)
    cost = np.full(len(val), np.nan, dtype=np.float32) if dump else None
    ent = np.full(len(val), np.nan, dtype=np.float32) if dump else None
    tot, n = 0.0, 0
    for b in range(0, len(starts), batch):
        s = starts[b:b + batch]
        xy = torch.from_numpy(np.stack([np.asarray(val[i:i + CTX + 1]) for i in s]).astype(np.int64)).to(device)
        logits = model(xy[:, :-1]).float()
        logp = F.log_softmax(logits, dim=-1)
        c = -logp.gather(-1, xy[:, 1:, None]).squeeze(-1) / LN2
        tot += c.sum().item(); n += c.numel()
        if dump:
            h = -(logp.exp() * logp).sum(-1) / LN2
            idx = (s[:, None] + 1 + np.arange(CTX)[None, :]).ravel()
            cost[idx] = c.cpu().numpy().ravel()
            ent[idx] = h.cpu().numpy().ravel()
    model.train()
    return tot / n, cost, ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bytes", type=int, default=20_000_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-dump", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test only")
    a = ap.parse_args()

    out = os.path.join(RUNS, a.name)
    os.makedirs(out, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)  # same data order for a given seed, whatever the model
    train, val = load_split("train"), load_split("val")

    model = PlainGPT(a.layers).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
    steps = a.bytes // (a.batch * CTX)
    if a.max_steps:
        steps = a.max_steps
    warm = min(100, steps // 10)

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        p = (s - warm) / max(1, steps - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    meta = dict(vars(a), steps=steps, device=device, params=model.n_params(),
                flops_per_byte=flops_per_byte(a.layers))
    log = open(os.path.join(out, "log.jsonl"), "w")
    log.write(json.dumps({"meta": meta}) + "\n")
    curve = []
    checkpoints = {int(steps * f / 10) for f in range(1, 11)}
    t0 = time.time()
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        x, y = get_batch(train, rng, a.batch, device)
        loss = F.cross_entropy(model(x).view(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s % 100 == 0 or s == steps - 1:
            rec = {"step": s, "bpc": loss.item() / LN2, "lr": lr_at(s), "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(a.name, rec, flush=True)
        if (s + 1) in checkpoints and not a.max_steps:
            # learning curve on a fixed 262,144-byte slice of dev-B (first 512 windows)
            bpc, _, _ = evaluate(model, val, device, start=DEV_SPLIT, stop=DEV_SPLIT + 512 * CTX + 1)
            curve.append({"step": s + 1, "bytes": (s + 1) * a.batch * CTX, "devB_slice_bpc": bpc})
    train_sec = time.time() - t0
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    result = {"meta": meta, "train_sec": train_sec, "curve": curve}
    if not a.no_dump and not a.max_steps:
        bpc, cost, ent = evaluate(model, val, device, dump=True)
        np.savez_compressed(os.path.join(out, "dump.npz"), cost=cost, ent=ent)
        result["val_bpc"] = bpc
        result["devA_bpc"] = float(np.nanmean(cost[:DEV_SPLIT]))
        result["devB_bpc"] = float(np.nanmean(cost[DEV_SPLIT:]))
    elif not a.max_steps:
        bpc, _, _ = evaluate(model, val, device, start=0, stop=DEV_SPLIT)
        result["devA_bpc"] = bpc
    result["total_sec"] = time.time() - t0
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=1)
    print("DONE", a.name, {k: v for k, v in result.items() if k.endswith("bpc") or k.endswith("sec")}, flush=True)


if __name__ == "__main__":
    main()
