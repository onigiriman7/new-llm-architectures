# PlanSpell: a plan-then-spell character-level transformer

A deep dive into the design, the reasoning behind each component, and how to test it against nanoGPT on enwik8.

> **Status: a design, not a result.** Nothing here has been built or run. Every "expected effect" is a hypothesis. Benchmark numbers quoted from the literature are from memory and should be verified before citing. The code is an untested sketch. A literature check is needed before claiming novelty; hierarchical and word-aware character models exist.

---

## Contents

1. [The task: compression and BPC](#1-the-task-compression-and-bpc)
2. [The dataset and baselines](#2-the-dataset-and-baselines)
3. [Where the bits go](#3-where-the-bits-go)
4. [The design principle](#4-the-design-principle)
5. [Architecture overview](#5-architecture-overview)
6. [Components, one by one](#6-components-one-by-one)
7. [One position, step by step](#7-one-position-step-by-step)
8. [Awareness as a controller](#8-awareness-as-a-controller)
9. [Training](#9-training)
10. [Implementation sketch (Stage A)](#10-implementation-sketch-stage-a)
11. [Evaluation protocol](#11-evaluation-protocol)
12. [Where the gains should come from](#12-where-the-gains-should-come-from)
13. [Risks and how they would show up](#13-risks-and-how-they-would-show-up)
14. [Open questions and related work to check](#14-open-questions-and-related-work-to-check)
15. [Glossary](#15-glossary)

---

## 1. The task: compression and BPC

### What compression is

A file is a sequence of symbols. Compression writes the same information in fewer bits, recoverably. The trick is to give **short codes to likely symbols and long codes to unlikely ones**.

The ideal cost of a symbol with probability *p* is:

```
cost = -log2(p)  bits
```

| p | cost |
|---|---|
| 1/2 | 1 bit |
| 1/8 | 3 bits |
| 0.99 | ~0.014 bits (expected, nearly free) |
| 0.001 | ~10 bits (a surprise, expensive) |

A symbol's cost is how **surprised** the model was. This is why **prediction and compression are the same problem**: a better predictor is a better compressor.

### How a language model is scored

At every position the model outputs a full probability distribution over the next character. We look up the probability it gave to the character that **actually came next** and charge `-log2(p)`.

Worked example, text `c a t s`:

| Actual char | Probability model gave it | Cost (bits) |
|---|---|---|
| c | 0.5 | 1 |
| a | 0.25 | 2 |
| t | 0.5 | 1 |
| s | 0.125 | 3 |

Total 7 bits over 4 characters, so **BPC = 7 / 4 = 1.75**.

### Bits versus nats

PyTorch's `cross_entropy` uses the natural log, so it reports **nats**. The loss is already the averaged log-cost; you never take another log of it.

```
BPC          = loss_in_nats / ln(2) = loss_in_nats / 0.6931
nats per char = BPC * 0.6931
compression ratio = 8 / BPC
```

### Why the metric is honest

- Probabilities must sum to 1 at each position, so confidence has to be earned. A model that puts 0.99 on a wrong guess pays about 10 bits.
- BPC is the size an arithmetic coder driven by the model would achieve. Compressor and decompressor run the same model on the same past text, so probabilities can change at every step without ambiguity.
- Consequence for this design: **the final output must be a proper probability distribution.** No reranking or filtering trick is allowed.

---

## 2. The dataset and baselines

**enwik8** is the first 10^8 bytes of an English Wikipedia XML dump (March 2006), from Matt Mahoney's Large Text Compression Benchmark. It contains wiki and XML markup, English prose, and some non-Latin text. Standard split: first 90M bytes train, next 5M validation, last 5M test. The vocabulary is bytes (205 distinct values used; use 256).

Reference table (from memory; verify before citing):

| Method | Approx. BPC | Notes |
|---|---|---|
| Uniform over ~205 symbols | ~7.7 | Random guessing |
| Order-0 byte entropy | ~5.1 | Frequencies only, no context |
| gzip -9 | ~2.92 | |
| bzip2 | ~2.3 | |
| xz | ~2.0 | |
| mLSTM (2016) | ~1.24 | |
| Plain transformer, 12 layers | ~1.1 | Fixed-length chunks |
| Transformer-XL, large | ~1.0 or below | Segment memory |
| cmix | ~1.19 | Hours of compute |

Estimate (not measured): a nanoGPT-style model of 12 layers, d=512, context 512 (~38M parameters) should land around 1.1 to 1.25 BPC depending on training budget.

**What counts as a real gain.** Seed-to-seed noise is about 0.003 to 0.01 BPC at small scale. Differences under about 0.01 are noise. A 0.02 gain at matched parameters *and* matched FLOPs is meaningful.

---

## 3. Where the bits go

Three facts about enwik8 drive the design.

1. **Entropy is very non-uniform.** After `q`, `u` is almost certain. After a space, the next letter may cost 4 bits. Inside markup, almost nothing.
2. **Most bits are paid at word starts.** The first letter or two of a word carries the uncertainty. After that, the rest of the word is mostly determined.
3. **Exact repetition is common** (tags, names, templates).

A plain transformer spends the **same compute at every character** and has to build planning and copying skills implicitly inside its layers.

This is a hypothesis about the data, and the first experiment (section 11) is to measure it on a trained baseline.

```
 bits per character position (illustrative shape, not measured)

 cost
  |  #
  |  #
  |  #     #
  |  #  .  #  .  .
  |  #  .  #  .  .  .
  +--t--h--e--_--q--u--i--c--k--_-->
     word start        word start
```

---

## 4. The design principle

Humans guess the next letter of English at roughly 1 bit per character (Shannon, 1951), close to the best neural models. Three roles seem to be involved:

1. **Intuition**: fast, non-verbal, automatic impulses.
2. **Verbal thought**: slower, forming explicit concepts (here, a word).
3. **Awareness**: a dial that decides when to switch to verbal thought, when to stop, and when to abandon a line of thought.

> **Hold a plan, check it against reality, and only think hard when the plan breaks.**

Mapping to the model:

| Human role | Module | Job |
|---|---|---|
| Intuition | Intuition tick | Emit the next-character distribution (spelling from a plan) |
| Verbal thought | Verbal tick | Form a plan vector `z` for the word |
| Awareness | Controller | Decide when to plan, re-plan, or coast |

Two design decisions follow from the discussion:

- **Verbal and intuition ticks do not run in the same tick.** Verbal ticks think but do not speak; they write a plan. Intuition ticks speak, reading the plan.
- **The plan is a continuous vector, not a discrete word choice.** This avoids the gradient problem of discrete decisions and keeps the plan private (no transmitted bits).

---

## 5. Architecture overview

### Block diagram (Mermaid)

```mermaid
flowchart TD
    X["Character history x_1..x_t"] --> TR["Causal trunk<br/>(small transformer)"]
    TR --> H["Context states H_1..H_t"]

    subgraph LOOP["Per-position tick loop"]
        AW["Awareness<br/>(controller)"]
        VB["Verbal tick<br/>writes plan z"]
        IN["Intuition tick<br/>reads z, emits p(next char)"]
        EN["Entropy and match readout"]
        AW -- "plan needed or broken" --> VB
        AW -- "autopilot" --> IN
        VB --> Z[("Plan slot z<br/>+ trust signal")]
        Z --> IN
        IN --> EN
        EN -- "surprise signal" --> AW
    end

    H --> VB
    H --> IN
    IN --> OUT["Proper distribution over 256 bytes<br/>BPC = -log2 p(true char)"]
```

### Block diagram (ASCII, for viewers without Mermaid)

```
 characters x_1..x_t
        |
        v
 +--------------------+
 |   Causal trunk     |   a few transformer layers
 +--------------------+
        |  context states H_1..H_t
        v
 +------------------------------------------------------+
 |  PER-POSITION TICK LOOP                              |
 |                                                      |
 |    +-------------+   plan needed / broken            |
 |    |  AWARENESS  |---------------------+             |
 |    | (controller)|                     v             |
 |    +-------------+              +-------------+      |
 |      ^      |                    | VERBAL tick |      |
 |      |      | autopilot          | writes z    |      |
 |      |      |                    +-------------+      |
 |      |      |                           |              |
 |      |      |                           v              |
 |      |      |                  +----------------+      |
 |      |      |                  | plan slot z    |      |
 |      |      |                  | + trust signal |      |
 |      |      |                  +----------------+      |
 |      |      v                           |              |
 |      |  +----------------+              |              |
 |      |  | INTUITION tick |<-------------+              |
 |      |  | reads z, emits |                             |
 |      |  | p(next char)   |                             |
 |      |  +----------------+                             |
 |      |         |                                       |
 |      +---------+  entropy + "did the last letter       |
 |        surprise     match the plan?"                   |
 +------------------------------------------------------+
        |
        v
 proper distribution over 256 bytes  ->  cost = -log2 p(true char)
```

### Data flow in one sentence

The trunk reads the text; at word boundaries (or when the plan breaks) a verbal tick writes a plan vector `z`; an intuition tick reads `z` and the recent characters and outputs the next-character distribution; awareness watches surprise and decides what happens next.

---

## 6. Components, one by one

Each entry gives **what it is, why it exists, the expected effect on compression, and how it could fail**.

### 6.1 Causal trunk

- **What:** a small nanoGPT-style transformer (a few layers) producing a state `H_t` for every position. Causal mask throughout.
- **Why:** the verbal and intuition ticks need a representation worth attending to. It is the perception stage.
- **Effect on compression:** none by itself. It is deliberately nanoGPT-like so that any gain can be attributed to the tick machinery.
- **Failure mode:** if the trunk is strong enough on its own, it may make the rest redundant (see 6.8 and section 13).

### 6.2 Plan slot `z` and the verbal tick

- **What:** a persistent vector `z` meaning "the word I expect here". A verbal tick forms it by attending over trunk states. It emits no character.
- **Why:** words are the natural unit of predictability. A plan lets the model commit to a word-level hypothesis once and reuse it for several letters, instead of re-deriving the word at every position.
- **Effect on compression:** moves uncertainty to the word boundary, where it belongs, and lowers the cost of the letters that follow. The bits are **moved, not removed**: the uncertainty about which word comes next is still paid, mostly at the first letter or two. The total improves only if the plan is better informed than what a plain transformer implicitly computes.
- **Causality:** `z` is formed only from text before the position it is used for. It is a guess, not a peek.
- **Why continuous:** gradients flow from the spelling loss into the verbal tick through intuition's use of `z`, so no word labels are needed and no discrete choice blocks learning.
- **Failure mode:** the trunk ignores `z` (the "dead channel"). See the auxiliary loss in section 9.

### 6.3 Intuition tick

- **What:** a cheap head that reads `z` and recent characters through attention and outputs the next-character distribution. It runs at **every** position.
- **Why:** every character needs a prediction, and spelling a planned word is verification, not inference.
- **Effect on compression:** when `z` is right, probability on the planned letter can reach roughly 0.95, costing about 0.07 bits instead of about 1. When there is no plan or the plan is stale, it falls back to ordinary prediction from context.
- **Failure mode:** over-trusting a wrong plan (see 6.4).

### 6.4 Plan-trust signal

- **What:** one or a few scalars given to intuition describing how reliable `z` currently is: how many letters of the current word have matched the plan, and the verbal tick's own certainty.
- **Why:** confidence is dangerous. A wrong plan trusted at 0.95 leaves the true letter at around 0.01, which costs about 6.6 bits.
- **Effect on compression:** protects against large penalties from overconfident wrong plans, the main way this design could lose to a plain transformer.

### 6.5 Attention steering (tick query)

- **What:** each tick's attention query is built from the previous tick's output, so successive ticks look at different parts of the history. This follows the idea in the Continuous Thought Machine (CTM) paper (recalled from memory; check the paper).
- **Why:** planning the next word needs the previous words; spelling needs the letters of the current word. One fixed attention pattern cannot serve both.
- **Effect on compression:** better evidence retrieval for the plan, especially for repeated names and markup, where the right evidence is a specific earlier occurrence.

### 6.6 Awareness (controller)

Covered in detail in [section 8](#8-awareness-as-a-controller). In short: it decides when to run a verbal tick, when to coast on intuition, when to discard the plan and re-plan, and where to point attention.

- **Why:** without it, the model either re-thinks everywhere (expensive) or never re-thinks (brittle).
- **Effect on compression:** mostly **bits per FLOP**. It improves raw BPC only through well-timed re-planning, which stops a stale plan from costing bits on every following letter.

### 6.7 Neuron history (optional, verbal head only)

- **What:** each neuron keeps a short window of its own recent activations and applies a small private function to it (the CTM idea). Some neurons are slow (long windows) and some fast.
- **Why:**
  - gives awareness a "has the plan settled?" signal that is stronger than output entropy alone (a model can be confidently wrong and stable);
  - lets slow neurons hold word identity while fast neurons handle the current letter;
  - the plan-and-spell split becomes a property of the architecture instead of something the loss must discover.
- **Effect on compression:** unknown. As far as I recall, CTM results were on maze, parity and image tasks, not language modelling.
- **Caveat:** it adds parameters and compute, so any gain could come from size rather than temporal structure. The fair comparison is a parameter-matched GRU tick loop.
- **Recommendation:** add it **last**, and ablate it **first**.

### 6.8 Output distribution

- **What:** the prediction is always a proper distribution over 256 byte values from the final intuition tick. If several ticks contribute, they are combined as a normalized mixture.
- **Why:** BPC is only meaningful for a valid distribution.
- **Effect:** keeps every gain honest and comparable to nanoGPT.

### Component summary

| Component | Targets | Expected effect | Confidence |
|---|---|---|---|
| Trunk | Perception | Baseline-like | n/a |
| Plan slot `z` + verbal tick | Word-start cost, spelling cost | Main possible BPC gain | Low to medium |
| Intuition tick | Spelling cost | Cheaper letters after a good plan | Medium |
| Trust signal | Overconfidence | Prevents large penalties | Medium |
| Attention steering | Evidence retrieval | Better plans, repeats | Low to medium |
| Awareness | Compute, re-planning | Bits per FLOP; small BPC gain | Low |
| Neuron history | Plan stability signal | Unknown | Low |
| Proper output distribution | Metric honesty | Keeps results valid | High |

---

## 7. One position, step by step

Text: `the quick brown fox`, scoring the word `fox`. The bit values below are **invented** to show the shape of the effect, not measured.

```mermaid
sequenceDiagram
    participant A as Awareness
    participant V as Verbal tick
    participant Z as Plan slot z
    participant I as Intuition tick
    Note over A: after "brown " (word boundary)
    A->>V: no plan yet, run verbal tick
    V->>Z: write z ("short animal word, maybe fox")
    Z->>I: plan + trust
    I-->>A: predicts "f", cost ~2.0 bits
    Note over A: "f" matched plan, entropy low
    A->>I: autopilot
    Z->>I: same z, trust up
    I-->>A: predicts "o", cost ~0.1 bits
    A->>I: autopilot
    I-->>A: predicts "x", cost ~0.05 bits
```

Comparison (invented numbers, same text):

| Step | Plain transformer | PlanSpell |
|---|---|---|
| Predict `f` | ~2.5 bits | ~2.0 bits (plan is better informed, still uncertain) |
| Predict `o` | ~0.6 bits | ~0.1 bits |
| Predict `x` | ~0.3 bits | ~0.05 bits |
| Compute | full depth, 3 positions | 1 verbal tick + 3 intuition ticks |

### When the plan is wrong

Text is `dog` but the plan said `fox`.

```mermaid
sequenceDiagram
    participant A as Awareness
    participant V as Verbal tick
    participant Z as Plan slot z
    participant I as Intuition tick
    A->>V: word boundary
    V->>Z: z = "fox"
    Z->>I: plan + trust
    I-->>A: predicts "f", true char is "d", expensive
    Note over A: contradiction, surprise spikes
    A->>V: re-plan with "d" now in context (and the old z)
    V->>Z: z' = "d-word, maybe dog or dig"
    Z->>I: plan + lower trust
    I-->>A: predicts "o" cheaply
```

**Important:** the cost of the bad `f` prediction is already paid. In BPC evaluation the true text is fixed and each character is scored once, with the prediction made before it is seen. **Re-planning revises the plan, not the past output.** True deletion of a draft is possible only in generation, where the model writes its own text (see section 14).

---

## 8. Awareness as a controller

Awareness is the most distinctive part of the design. It owns the plan and the policy, not just a stopping signal.

### Inputs

- prediction entropy of the last tick
- whether the last letter matched the plan
- position within the word, and word-boundary cues from the data
- optionally, neuron-history features (is the plan still moving?)

### State machine

```mermaid
stateDiagram-v2
    [*] --> NoPlan
    NoPlan --> Planning: word boundary or no plan
    Planning --> Coasting: plan written
    Coasting --> Coasting: letter matched, entropy low
    Coasting --> Planning: letter contradicted plan (re-plan)
    Coasting --> Planning: entropy high mid-word (re-plan)
    Coasting --> NoPlan: word ended
```

### Actions

| Action | Trigger | Cost |
|---|---|---|
| Run a verbal tick (new plan) | Word boundary, or no plan exists | One verbal tick |
| Autopilot (intuition only) | Plan matched, entropy low | Cheapest |
| Re-plan | Last letter contradicted the plan, or entropy high mid-word | One verbal tick |
| Reposition attention | Plan fine, evidence is elsewhere | One extra attention step |

### Why this should help

A stale plan costs bits at **every following letter**. So the loss itself rewards refreshing a plan at the right moment, and a small compute penalty rewards not refreshing it unnecessarily. Surprise does triple duty: it is the training loss, the trigger for thinking, and the signal for the plan's reliability.

### Honest limits

- Awareness decisions depend on earlier outputs, which breaks the one-pass teacher-forcing trick. See the staged training in section 9.
- A hard switch has no gradient, so training uses a soft gate (weighted blend) and hardens it at inference.
- It may collapse to always-on or always-off. The compute penalty and a schedule help; monitor the fire rate.

---

## 9. Training

### Losses

| # | Loss | Purpose |
|---|---|---|
| 1 | Cross-entropy on the final distribution at every position | The only loss that matters for the metric |
| 2 | Auxiliary word loss: at word boundaries, `z` predicts the upcoming word (top 10 to 30k words plus an "other" class) or its first few letters, **annealed to zero** | Prevent the dead channel. Annealing means the behaviour survives only if it helps BPC |
| 3 | Compute penalty: small cost per verbal tick | Teaches awareness that thinking has a price |
| 4 | Optional CTM-style tick selection: when several ticks run at one position, use loss at the best tick and the most certain tick; keep cross-entropy on the final output for calibration | Lets ticks organize themselves without a halting head |

Word boundaries come from the data (spaces and punctuation), so loss 2 needs no labels.

### Staged schedule

```mermaid
flowchart LR
    A["Stage A<br/>Forced plans at word boundaries<br/>no awareness, no re-planning<br/>fully parallel"] --> B["Stage B<br/>Fixed two-pass re-planning<br/>pass 1: boundary plans<br/>pass 2: re-plan where surprised"]
    B --> C["Stage C<br/>Learned awareness policy<br/>soft gate in training<br/>hard threshold at inference"]
```

- **Stage A** is as cheap to train as a transformer. If Stage A does not beat the baseline, the later stages will not rescue the idea.
- **Stage B** avoids sequential rollout using teacher forcing: the true text is known, so pass 1 computes surprise at every position, and pass 2 re-plans where pass 1 was surprised.
- **Stage C** replaces the hand rules with a learned policy.

### Training throughput caveat

Sequential ticks reduce training speed per step. Inference savings (verbal ticks about once per word, roughly every 5 to 6 characters in prose, to be measured) do not automatically give wall-clock savings in batched training.

---

## 10. Implementation sketch (Stage A)

**Untested.** Written to communicate the data flow. Shapes and details need debugging.

Causality convention: `H_t` is the state after reading character `t` and predicts character `t+1`. A "boundary" is a position `t` where character `t` is a non-alphanumeric byte (space, punctuation, markup character). The plan for positions `t+1, ...` until the next boundary is formed at the last boundary `<= t` from `H_{<=t}` only.

```python
import torch, torch.nn as nn, torch.nn.functional as F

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
        # auxiliary: z predicts the next word id (annealed away)
        self.aux = nn.Linear(d, max_words)

    def forward(self, x, is_boundary, causal_mask):
        # x: (B,T) byte ids. is_boundary: (B,T) bool, from the data.
        B, T = x.shape
        h = self.trunk(self.emb(x), mask=causal_mask)            # (B,T,d), causal

        # index of the last boundary <= t for every t (cummax of boundary positions)
        pos = torch.arange(T, device=x.device).expand(B, T)
        last_b = torch.where(is_boundary, pos, torch.zeros_like(pos)).cummax(1).values

        # plan formed AT each position from H_{<=t} only (causal), then gathered
        q = self.plan_q(h)
        z_all, _ = self.plan_attn(q, h, h, attn_mask=causal_mask)
        z_all = z_all + self.plan_mlp(z_all)                     # (B,T,d)
        z = z_all.gather(1, last_b.unsqueeze(-1).expand(-1, -1, h.size(-1)))

        # trust: how far into the word (distance since boundary), plus plan certainty
        dist = (pos - last_b).float().unsqueeze(-1)              # (B,T,1)
        trust = torch.sigmoid(self.trust(z)) * torch.exp(-0.1 * dist)

        # intuition: fuse state + plan + trust, one more attention read, then output
        u = self.fuse(torch.cat([h, z, trust], dim=-1))
        u2, _ = self.spell_attn(u, h, h, attn_mask=causal_mask)
        logits = self.out(u + u2)                                # (B,T,V)
        aux_logits = self.aux(z_all)                             # used at boundary positions
        return logits, aux_logits

def loss_fn(logits, targets, aux_logits, aux_targets, aux_mask, aux_weight):
    # main: cross-entropy in nats; BPC = ce / ln 2
    ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    aux = F.cross_entropy(aux_logits[aux_mask], aux_targets[aux_mask]) if aux_mask.any() else 0.0
    return ce + aux_weight * aux, ce
```

Notes on the sketch:

- The plan is computed at every position for simplicity, then selected at the last boundary. A real implementation would compute it only at boundaries, which is where the compute saving comes from.
- Stage A has no awareness and no re-planning. Re-planning (Stage B) adds a second pass that recomputes `z` at positions where pass 1 was surprised.
- The `trust` term here is a crude stand-in (decay with distance from the boundary). A better signal uses match history within the word.
- Evaluation must report `ce / ln(2)` as BPC, per original byte.

---

## 11. Evaluation protocol

### Fix these before comparing anything

1. **Context handling:** non-overlapping 512-byte blocks (simple, pessimistic) or sliding window with stride. Use the same one for every model.
2. **Split:** develop on validation; report the 5M test split once at the end.
3. **Vocabulary:** bytes (256); report BPC per original byte.
4. **Budget:** fix tokens seen or wall-clock; report BPC versus tokens **and** BPC versus FLOPs.
5. **Dynamic evaluation** (adapting weights at test time) goes in a separate column.

### Baselines

| ID | Model | Purpose |
|---|---|---|
| B0 | nanoGPT, 12L, 8 heads, d=512, ctx 512 | Reference |
| B1 | FLOPs-matched nanoGPT (wider or deeper) | **The baseline that matters** |
| B2 | nanoGPT + auxiliary word-prediction loss only | Checks whether the aux loss alone explains any gain |

### Ablations

| ID | Change | Question it answers |
|---|---|---|
| A1 | No plan slot `z` | Does the plan matter at all? |
| A2 | Forced boundary plans, no re-planning | What does re-planning add? |
| A3 | No awareness (forced rules) | What does the learned policy add? |
| A4 | No trust signal | Is overconfidence hurting? |
| A5 | Neuron history on, off, and parameter-matched GRU | Is history real or just more parameters? |
| A6 | No auxiliary word loss | Is the dead channel happening? |

### Diagnostics (run these first, at small scale)

1. **Where the bits go (baseline):** per-character loss of a trained nanoGPT, split by class (inside markup, word-initial, word-internal, after-space). If most loss is at word starts and interiors are nearly free, the premise holds. If it is spread evenly, adaptive planning has less to offer.
2. **Bits by position within a word:** the key curve. A good result is a sharper drop after the first letter than the baseline shows.
3. **Probe for the plan in the baseline:** a linear classifier on the residual stream at word starts, predicting the next word or its first letters, per layer. High accuracy in middle layers means a plain transformer already forms plans.
4. **Probe `z` in PlanSpell:** does it predict the upcoming word? Does it beat the baseline probe?
5. **Re-plan events:** do they fire when the plan was actually wrong, and does cost drop afterward?
6. **Fire rate of verbal ticks:** per word, and by character class.
7. **Depth sweep of the baseline** (6, 12, 24 layers): if deeper models improve mostly on word starts and ambiguous words, the depth bottleneck argument (6.2 below) is real.

### Noise control

Three seeds per configuration, three model sizes for scaling curves. Treat differences under about 0.01 BPC as noise.

---

## 12. Where the gains should come from

Ranked by my confidence (all unmeasured):

1. **Cheaper spelling after a correct plan.** Likely real but modest, because plain transformers already predict word interiors well.
2. **Better plans at word starts** through steered attention and re-planning. The main place a **BPC** gain could appear, and the least certain.
3. **Compute savings** from autopilot, with verbal ticks about once per word. A **bits-per-FLOP** gain, not a BPC gain.

### Where a plain transformer might already do this

If the baseline already captures the behaviour, it would be spread across attention and MLPs through the residual stream:

| This design | Plain transformer analogue |
|---|---|
| Plan `z` | A direction in the residual stream at word-start positions, middle layers |
| Forming the plan | Attention gathers current and previous word letters; MLPs act as memory ("these letters in this context mean *fox*") |
| Spelling from the plan | Later layers at later positions attend back to the word-start state |
| Re-planning | Every position recomputes "which word am I in?" at full cost |
| Trust | Final-layer logit scale and confidence-regulating components (recalled from interpretability work) |

Where it could fall short, which is the opening for this design:

- **Re-planning is always on** and always full cost.
- **Plans cannot be refined across positions** without spending depth, since a position can only read earlier states from lower layers. A persistent `z` is a recurrent state without this limit.
- **No component decides when to think harder.**

If the baseline forms plans well, expect an efficiency gain only. If it forms them poorly, there is room for a BPC gain.

---

## 13. Risks and how they would show up

| Risk | Symptom | Mitigation |
|---|---|---|
| Dead channel: trunk ignores `z` | Probe accuracy on `z` low; no change when `z` is zeroed | Auxiliary word loss, annealed |
| Plain transformer already does it | A1 (no `z`) matches the full model | Report as an efficiency result |
| Overconfident wrong plans | BPC worse despite high plan accuracy; calibration poor | Trust signal; track calibration, not just accuracy |
| Awareness collapse | Fire rate near 0% or 100% | Compute penalty, scheduled hardening, fire-rate monitoring |
| Gain explained by more parameters | A5 parameter-matched GRU matches | Match parameters and FLOPs |
| Gain explained by the auxiliary loss | B2 matches the full model | Report honestly |
| Slow training | Throughput far below nanoGPT | Stage A is parallel; compute plans only at boundaries; bucket by tick count |
| Per-position early exit gives no batched speedup | No wall-clock gain in training | Savings appear at inference or with bucketing |

---

## 14. Open questions and related work to check

### Open questions

- Is the word the right planning unit for enwik8, which is full of markup, numbers and non-Latin text? Alternatives: variable-length segments learned from surprise.
- Should awareness see the plan's content, or only scalar signals?
- Can the plan persist across words (a sentence-level slot), giving a hierarchy of slots?
- Does neuron history help on language at all?

### Generation-time extension (not BPC-scorable)

In generation, the model writes its own text, so true backtracking is possible: draft a word, notice low confidence, erase it, write another. This relates to the original idea of candidate strings with pruning, and could be a second use of the same awareness mechanism. It cannot be scored with BPC, because scoring fixes the true text.

### Related work to check before claiming novelty

I recall these from memory and have not verified them:

- Continuous Thought Machines (ticks, neuron-level history, tick-selection loss)
- Hierarchical multiscale and Clockwork RNNs
- MegaByte and Hourglass transformers (byte or character models with hierarchy)
- Pointer and copy mechanisms; kNN-LM; induction-head interpretability
- Adaptive computation time and related early-exit methods
- Predictive coding and event segmentation in cognitive science

The distinctive combination here is likely the **awareness policy with discard-and-re-plan behaviour**, driven by the model's own surprise, on a plan vector that spelling reads. That claim needs a proper literature search.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| BPC | Bits per character: average `-log2 p(true char)` over the text |
| Nat | Unit of information using the natural log; PyTorch loss is in nats; `BPC = nats / 0.6931` |
| Cross-entropy | Average negative log probability given to the true symbol |
| Tick | One internal step of computation at a position |
| Verbal tick | A tick that forms the plan `z` and emits no character |
| Intuition tick | A tick that reads `z` and emits the next-character distribution |
| Plan `z` | Continuous vector representing the expected word |
| Trust | Signal for how reliable the current plan is |
| Awareness | The controller that picks the next action from surprise and match signals |
| Teacher forcing | Using the true previous text as input during training, which lets all positions be computed in parallel |
| Dead channel | A pathway the model never learns to use |
| FLOPs-matched | A baseline given the same average compute per character |
| Induction head | An attention circuit in transformers that copies what followed an earlier occurrence of the current context |
