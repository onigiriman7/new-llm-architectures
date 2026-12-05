"""PlanSpell Stage A: forced plans at word boundaries, no awareness, no re-planning.

UNTESTED SKETCH, taken from section 10 of docs/PlanSpell_deep_dive.md.
It shows the data flow. Shapes and details still need debugging.

Causality convention: H_t is the state after reading character t and predicts
character t+1. A "boundary" is a position t where character t is a
non-alphanumeric byte (space, punctuation, markup). The plan used for positions
t+1, ... up to the next boundary is formed at the last boundary <= t, from
H_{<=t} only.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def boundary_mask(x: torch.Tensor) -> torch.Tensor:
    """(B,T) byte ids -> (B,T) bool, True where the byte is not ASCII alphanumeric."""
    is_digit = (x >= ord("0")) & (x <= ord("9"))
    is_upper = (x >= ord("A")) & (x <= ord("Z"))
    is_lower = (x >= ord("a")) & (x <= ord("z"))
    return ~(is_digit | is_upper | is_lower)


class PlanSpellStageA(nn.Module):
    def __init__(self, V=256, d=512, trunk_layers=6, n_heads=8, max_words=20000):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.trunk = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, n_heads, 4 * d, batch_first=True, norm_first=True),
            trunk_layers)
        # verbal tick: a learned query attends over trunk states -> plan z
        self.plan_q = nn.Linear(d, d)
        self.plan_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.plan_mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.trust = nn.Linear(d, 1)
        # intuition tick: reads [H_t, z, trust]
        self.fuse = nn.Linear(2 * d + 1, d)
        self.spell_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.out = nn.Linear(d, V)
        # auxiliary: z predicts the next word id (annealed away during training)
        self.aux = nn.Linear(d, max_words)

    def forward(self, x, is_boundary, causal_mask):
        # x: (B,T) byte ids. is_boundary: (B,T) bool, from the data.
        B, T = x.shape
        h = self.trunk(self.emb(x), mask=causal_mask)            # (B,T,d), causal

        # index of the last boundary <= t for every t (cummax of boundary positions)
        pos = torch.arange(T, device=x.device).expand(B, T)
        last_b = torch.where(is_boundary, pos, torch.zeros_like(pos)).cummax(1).values

        # plan formed AT each position from H_{<=t} only (causal), then gathered.
        # A real implementation would compute it only at boundaries (the compute saving).
        q = self.plan_q(h)
        z_all, _ = self.plan_attn(q, h, h, attn_mask=causal_mask)
        z_all = z_all + self.plan_mlp(z_all)                     # (B,T,d)
        z = z_all.gather(1, last_b.unsqueeze(-1).expand(-1, -1, h.size(-1)))

        # trust: crude stand-in, plan certainty decayed by distance since boundary.
        # A better signal uses match history within the word.
        dist = (pos - last_b).float().unsqueeze(-1)              # (B,T,1)
        trust = torch.sigmoid(self.trust(z)) * torch.exp(-0.1 * dist)

        # intuition: fuse state + plan + trust, one more attention read, then output
        u = self.fuse(torch.cat([h, z, trust], dim=-1))
        u2, _ = self.spell_attn(u, h, h, attn_mask=causal_mask)
        logits = self.out(u + u2)                                # (B,T,V)
        aux_logits = self.aux(z_all)                             # used at boundary positions
        return logits, aux_logits


def loss_fn(logits, targets, aux_logits, aux_targets, aux_mask, aux_weight):
    """Returns (total loss, main cross-entropy in nats). Report BPC = ce / ln 2."""
    ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    aux = F.cross_entropy(aux_logits[aux_mask], aux_targets[aux_mask]) if aux_mask.any() else 0.0
    return ce + aux_weight * aux, ce
