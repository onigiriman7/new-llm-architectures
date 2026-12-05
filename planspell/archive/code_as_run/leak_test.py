"""Leak test: changing bytes after position t must not change any output at positions <= t.
Also a tagger sanity check on a hand-written string."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from model import PlainGPT
from common import tag_bytes, CLASSES


def leak_test(n_layers):
    torch.manual_seed(0)
    m = PlainGPT(n_layers).eval()
    x = torch.randint(0, 256, (2, 512))
    worst = 0.0
    with torch.no_grad():
        base = m(x)
        for t in [0, 1, 100, 300, 510]:
            x2 = x.clone()
            x2[:, t + 1:] = torch.randint(0, 256, x2[:, t + 1:].shape)
            out = m(x2)
            worst = max(worst, (out[:, :t + 1] - base[:, :t + 1]).abs().max().item())
            assert (out[:, t + 1:] - base[:, t + 1:]).abs().max().item() > 0  # future does matter
    return worst


if __name__ == "__main__":
    for L in (4, 5, 6):
        w = leak_test(L)
        print(f"layers={L}: max change at positions <= t when the future changes = {w:.2e}")
        assert w < 1e-5, "LEAK"
    s = b"The <b>cat</b> sat &amp; ran 42 caf\xc3\xa9s."
    cls = tag_bytes(np.frombuffer(s, dtype=np.uint8))
    print(" ".join(f"{chr(b) if b < 128 else hex(b)}:{CLASSES[c]}" for b, c in zip(s, cls)))
    print("leak test passed")
