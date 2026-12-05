# PlanSpell: analysis and experiment plan

> **Superseded (2026-12-02):** this is the v1 analysis. The current design is [MODEL.md](../../docs/MODEL.md) and the current tests are [SESSIONS.md](../../docs/SESSIONS.md). The analysis of what a plan can and cannot do in principle (section 1) still applies.

A close reading of the design in [PlanSpell_deep_dive.md](../0_original_idea/PlanSpell_deep_dive.md). For each block, it asks what the block can and cannot do in principle, fixes the parts the deep dive leaves open, and then sets out experiments that check two things:

1. **Does the block do the job it was designed for?** (mechanism)
2. **How many bits of the final compression does it account for?** (contribution)

> **Status:** this is a plan. Nothing here has been run. Run [first_test.md](first_test.md) first, then the design pilots in [pilot_plan.md](pilot_plan.md): their results update the v1 specification below before anything is frozen. Thresholds marked *provisional* should be fixed after the pilot (E0) and before any confirmatory run.

---

## Contents

0. [Summary of findings](#0-summary-of-findings)
1. [What the design really changes](#1-what-the-design-really-changes)
2. [Resolving the ambiguities: the v1 specification](#2-resolving-the-ambiguities-the-v1-specification)
3. [Problems in the Stage A code sketch](#3-problems-in-the-stage-a-code-sketch)
4. [Shared rules for every experiment](#4-shared-rules-for-every-experiment)
5. [Experiments, block by block](#5-experiments-block-by-block)
6. [Adding it up: each block's share of the compression](#6-adding-it-up-each-blocks-share-of-the-compression)
7. [Order, decision gates and cost](#7-order-decision-gates-and-cost)
8. [Decisions left open](#8-decisions-left-open)

---

## 0. Summary of findings

1. **A plan cannot move bits; it can only make the model better.** The total code length is the sum of each byte's cost, and the cost of each byte is set by the model's prediction for it. An ideal model has a fixed cost profile: a cheap word interior after an expensive first letter is a property of the text, not of planning. PlanSpell can win only by predicting better than the baseline at some positions. Whether the baseline leaves room for improvement, and where, has to be measured (E1).
2. **Stage A is close to a published design.** SpaceByte (Slagle, NeurIPS 2024) puts larger transformer blocks only after space-like bytes, because the first letter of a word is the hardest to predict. Its reported result is better compression at matched compute than other byte-level models. PlanSpell Stage A follows the same plan: extra computation at word boundaries, read by the bytes that follow. A Stage A win would **repeat SpaceByte's result rather than support what is new in PlanSpell**. A SpaceByte-style baseline is therefore required (B3).
3. **A stale plan can never hold more information than a fresh one.** The plan written at the last boundary is built from less text than a plan rebuilt at the current byte. Planning only at boundaries is therefore a way to **save compute**, not a way to gain information. Rebuilding the plan at every byte is the information upper bound, and it is a useful control (E6).
4. **What is actually new** is narrower than the deep dive suggests:
   - (a) re-planning mid-word, **triggered by the surprise the model has just felt** (BLT, a related design, starts a new chunk where it *predicts* high uncertainty; H-Net learns where chunks end);
   - (b) an explicit trust signal for the plan;
   - (c) a plan that is carried from one word to the next;
   - (d) a learned policy for when to think.
   The experiments are built to isolate these four.
5. **Several parts were left ambiguous and are now fixed** (section 2):
   - the boundary rule, including non-English bytes;
   - what "the letter matched the plan" means for a plan stored as a vector;
   - what trust is;
   - the auxiliary loss target;
   - how compute is counted;
   - how re-planning is trained without running the model one byte at a time.
6. **The code sketch has defects that would bias results** (section 3). The most serious: it has no position embeddings, and its trust signal falls the further into a word the model gets, which is the reverse of the design's intent.

Prior work checked for this plan: [SpaceByte, arXiv 2404.14408](https://arxiv.org/abs/2404.14408); [Byte Latent Transformer, arXiv 2412.09871](https://arxiv.org/abs/2412.09871); [H-Net dynamic chunking, arXiv 2507.07955](https://arxiv.org/abs/2507.07955). Feedback Transformer (Fan et al., 2020) is cited from memory and is relevant to item 4(c); check it before citing.

---

## 1. What the design really changes

### 1.1 The cost profile belongs to the text, not to the model

The cost of a file under a model `q` is `Σ_t −log2 q(x_t | x_<t)`. If `p` is the true distribution of the text, the best achievable cost at byte `t` is `−log2 p(x_t | x_<t)`. That number is the same whatever architecture is used. "The first letter is expensive and the rest is nearly free" describes `p`; a plain transformer, trained well enough, would show the same shape.

So the deep dive's phrase "the bits are moved, not removed" needs sharpening: **in principle no bits are moved**. A gain at the interior bytes (deep dive, section 12, item 1) exists only if the baseline gets those bytes wrong and could do better. A gain at word starts (item 2) exists only if the baseline is short of capacity there.

**Consequence for testing:** before building anything, measure the *headroom* in each class of byte. Headroom is how much a larger baseline improves on a smaller one at that class (E1b). If a model twice as large gains nothing on word interiors, no plan will either.

### 1.2 The three ways the design can actually help

| Lever | What it means | Blocks that use it | Kind of gain |
|---|---|---|---|
| **L1. Compute where it is needed** | Spend extra layers only at the hardest bytes (after boundaries, after surprises) | verbal tick, re-planning, awareness | Mainly better compression at equal compute; better compression at equal parameter count only if the baseline is short of capacity at those bytes |
| **L2. Reuse across positions and depth** | In a plain transformer, layer *n* at byte *t* reads only layer *n−1* of earlier bytes. A plan computed from the *top* of the trunk at a boundary gives later bytes access to a deeper view of that boundary. A plan carried from word to word goes further: it is a recurrent state whose depth keeps growing with the length of the text. | verbal tick; plan carried across words (Feedback Transformer-like) | Can improve compression at equal parameter count |
| **L3. Training bias** | The auxiliary loss and the plan bottleneck push the model toward word-level structure, which may help a small model trained on limited data | auxiliary loss, plan slot | Gain shrinks as model and data grow; must be checked against a baseline given the same auxiliary loss (B2) |

Each experiment below names the lever it tests.

### 1.3 Planning only at boundaries saves compute; it adds no information

In the Stage A sketch, the plan `z_all[t]` is already computed at every byte and then *replaced* by the stale value from the last boundary. With the same parameters, the fresh version can see everything the stale version sees and more, so it should match or beat it. The only arguments for the stale plan are:

- **compute:** it is computed only at about one byte in five (L1);
- **regularization:** with less capacity to use, the model might overfit less. On 90 MB of enwik8 at small scale this is unlikely to matter, but it can be tested.

This makes **"rebuild the plan at every byte"** the natural upper bound (control C-fresh in E6), and **equal compute per byte** the only fair basis for comparison.

### 1.4 How Stage A compares with SpaceByte, BLT and H-Net

| | Where the extra computation runs | What decides it | Reads |
|---|---|---|---|
| SpaceByte | after space-like bytes | fixed rule | global blocks over patch states |
| BLT | at the start of each patch | a small model's *predicted* next-byte entropy, from before the byte is seen | latent transformer over patches |
| H-Net | at learned chunk ends | learned, end-to-end | main network over chunks |
| **PlanSpell A** | after space-like bytes | fixed rule | verbal tick over all byte-level trunk states |
| **PlanSpell B and C** | boundaries **plus** mid-word re-plans | **realized** surprise, the cost of the byte just seen measured against the plan, then a learned policy | same, plus the previous plan |

The one new axis that can be tested cleanly is **realized surprise against predicted entropy as the trigger for extra thinking** (E9). Realized surprise is still causal: the byte at `t` has been scored before the re-plan for `t+1` is made.

---

## 2. Resolving the ambiguities: the v1 specification

Every experiment uses this specification unless it changes one item on purpose. Items marked *variant* are tested as alternatives.

### D1. Boundary (plan event) rule

- A byte is **space-like** if it is not an ASCII letter or digit and not a UTF-8 continuation byte (`0x80–0xBF`). This is SpaceByte's rule. It avoids the problem in the current `boundary_mask` helper, which treats every byte of Chinese or Cyrillic text as a boundary.
- A **plan event** happens at byte `t` if byte `t` is space-like and byte `t−1` is not. A run such as `]] ` produces one event.
- *Variant D1b:* an event at every space-like byte (E6).
- The causal convention is the deep dive's: the plan formed at event `t` uses `H_≤t` and serves bytes `t+1 …` until the next event. Nothing can look ahead to see whether a word really starts.

### D2. Trunk

- nanoGPT block (pre-LayerNorm, GELU, causal), with **learned position embeddings**, as in the baseline.
- Width `d`, `L_trunk` layers.

### D3. Verbal tick (writes the plan)

`z_b = MLP(Attn(q = W_q·h_b, keys and values = h_≤b)) + W_r·h_b`

- One attention read and one MLP, with the same width as the trunk.
- It is computed **only at plan events**, using packed indices, so compute is saved in reality and not only on paper.
- Before the first event in a window, the plan is a learned vector `z_0`.
- *Variant V-rec (plan memory):* the attention keys and values also include the earlier plans `z_<b`. This makes the plan recurrent across words (lever L2). It has to be computed one event at a time, which costs about T/5 sequential steps per window.

### D4. Plan readout (fixes "the letter matched the plan")

- Four small heads, `s_k(z) → distribution over 256 bytes`, for `k = 1…4`. Head `k` predicts byte `b+k`, the k-th byte after the event.
- These heads give one definition to three things the deep dive keeps separate:
  - the **auxiliary loss** (D7);
  - the **plan surprise** of a byte: `σ_t = −log2 s_k(z_b)[x_t]` with `k = t − b`, which defines "matched the plan";
  - a **probe** of what the plan contains (E4).
- Bytes past `k = 4` have no plan surprise defined; awareness then uses the main model's surprise instead.

### D5. Trust

Trust is a small feature vector given to the intuition tick, not one learned scalar:

- `k`: bytes since the plan event, clipped to 15 and embedded;
- `Λ_t`: how well the plan has matched so far, `−Σ_{j=1..k} σ_{b+j}`;
- `H_b`: the plan's own uncertainty, the entropy of `s_1(z_b)`.

All three are causal and cost almost nothing. Note that the intuition tick could in principle work these out from `z` and the bytes it already sees. Trust is therefore a **bias toward a useful shape** (lever L3), and its expected effect is small. E7 tests whether it matters.

### D6. Intuition tick (writes the prediction)

- `u_t = h_t + W_z·z_b(t) + W_τ·trust_t`.
- Then one transformer block (causal attention over `u` plus an MLP), then the output head.
- It runs at every byte.

### D7. Auxiliary loss

- Cross-entropy of the heads `s_1…s_4` at plan events, weight `α`.
- `α` starts at 0.3 and falls linearly to 0 by 60% of training (*provisional*).
- The heads **keep training after that, with gradients stopped before `z`**. This keeps them accurate as readouts for D4 and D5 without pushing on `z`.
- This replaces the deep dive's 20,000-word classifier. At `d = 512`, that classifier has 10 M parameters, which is about as many as the trunk. It also has no answer for markup or numbers.
- *Variant:* the word-ID head, used only as a probe in E4.

### D8. Re-planning (Stage B)

- Re-plan at a byte `t` that is not a plan event when the trigger signal goes over a threshold `τ`.
- `τ` is set on training data so that re-plans make up a target share ρ of all bytes.
- The new plan is built the same way as D3, from `h_≤t`; in variant *old-z* it also takes the previous `z` as input.
- **Training** uses two passes, all in parallel:
  - pass 1 runs with boundary plans only and computes the trigger signal at every byte;
  - pass 2 adds re-plans wherever pass 1 went over the threshold.
- **Evaluation** uses the exact rule one byte at a time, where each re-plan can change later surprises. The gap between the two passes and the exact rule is reported, because it measures how much training and use differ.

### D9. Awareness (Stage C)

- A gate `g_t = sigmoid(a(features_t))`. The features are:
  - the plan surprise `σ_t`;
  - the main model's surprise `−log2 q(x_t)`;
  - the entropy of the last prediction;
  - `k`;
  - whether byte `t` is space-like;
  - `Λ_t`.
- Plan update: `z_t = g_t·V(h_≤t) + (1 − g_t)·z_{t−1}`. Because `V` does not read the previous `z`, this update is **linear in z**. The whole sequence can therefore be computed in parallel with an associative scan, which settles the deep dive's worry that awareness forces one-byte-at-a-time training.
- Training:
  - soft gate first, plus a penalty `λ·mean(g)`;
  - then a straight-through hard gate for the last 20% of steps.
- Evaluation uses a hard threshold at 0.5. Plan events (D1) are always forced on.

### D10. Output

- A softmax over 256 bytes. Nothing is added after it.
- BPC equals cross-entropy in nats divided by ln 2, counted per original byte.

### D11. Counting compute

- Forward FLOPs per byte are approximately:
  - 2 × the parameters used at that byte;
  - plus `2·n_ctx_avg·d` for each attention layer, where `n_ctx_avg` is the average number of earlier bytes attended to.
- Modules that run only at events are counted with the event rate **measured on validation data**.
- Every model reports parameters, FLOPs per byte and event rate. Two models count as matched when they are within ±3% of each other.

### D12. Plans and evaluation windows

- Validation and test use non-overlapping 512-byte windows, the same for all models.
- The plan state resets at each window, using `z_0`.
- *Optional, applied to all models:* a sliding window with stride 128, for a final number closer to the literature.

---

## 3. Problems in the Stage A code sketch

These apply to [`src/model_stage_a.py`](model_stage_a.py). The code should be changed to match section 2 before E0.

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | No position embeddings. `nn.TransformerEncoder` adds none. | Unfair against nanoGPT and weakens the trunk | Add learned position embeddings (D2) |
| 2 | Trust is `sigmoid(·)·exp(−0.1·dist)`, which **falls** the further into the word the model gets | The opposite of "trust grows as letters match" | Use the D5 features |
| 3 | The plan is computed at every byte and then gathered | No compute saved, so the FLOPs comparison would be wrong | Compute only at events, using packed indices (D3) |
| 4 | When a window has no boundary yet, `last_b` defaults to 0, so the plan comes from byte 0 | The first plan in a window is arbitrary | Use a learned `z_0` |
| 5 | `boundary_mask` treats every non-ASCII byte as a boundary | Constant re-planning inside non-Latin text | D1 rule |
| 6 | The 20,000-word auxiliary head adds about 10 M parameters at `d = 512` | Distorts parameter counts; no word labels for markup | D7 byte-lookahead heads; leave auxiliary heads out of parameter counts in every model |
| 7 | Mask conventions are mixed: the `nn.TransformerEncoder` mask and the `MultiheadAttention` `attn_mask` must both mean True = blocked | A silent leak of future bytes if one is a float mask | One shared boolean mask, plus the leak test in E0 |
| 8 | The word-ID target for the auxiliary loss is never defined | Not reproducible | D7 |

---

## 4. Shared rules for every experiment

### Data

- enwik8, with the standard split of 90M bytes for training, 5M for validation and 5M for test.
- **Validation only** during development. **Test once**, for the final confirmatory comparison.
- Every model sees the same batches in the same order for a given seed.

### Two scales: screen first, then confirm

Sized for a MacBook Air M1 with 8 GB; all costs are estimates to be measured in E0.

| Scale | Model | Training bytes | Purpose | Est. time per run |
|---|---|---|---|---|
| **XS** | d=192, 4 layers, ctx 512, about 1.8M parameters | 20M | Screening ablations, 1–2 seeds | ~10 min |
| **S** | d=256, 6 layers, ctx 512, about 4.7M parameters | 60M | Confirmatory runs, 3 seeds | ~65 min |
| **S2** | d=256, 12 layers | 60M | Headroom only (E1b), 1 seed | ~2.2 h |

The time estimates assume about 0.5 TFLOP/s effective on MPS and must be replaced by the throughput measured in E0. A larger L scale (d=512, 12 layers, as in the deep dive) is out of reach on this machine. A result at S tells us whether the idea is worth scaling up; it does not prove it works at scale.

### Baselines

| ID | Model | Matched on |
|---|---|---|
| B0 | nanoGPT, the reference size for the scale | n/a |
| B1-F | nanoGPT with more or fewer layers or width to match PlanSpell's FLOPs per byte | compute |
| B1-P | nanoGPT matched to PlanSpell's parameter count | parameters |
| B2 | B0 plus the D7 lookahead heads at plan events (multi-byte prediction) | parameters of B0 |
| B3 | SpaceByte-style: the same trunk and output, global blocks at D1 events over the sequence of patch states, output added to the bytes that follow | FLOPs of PlanSpell A |
| B-curve | B0 at 4 sizes (for example 3, 4, 6 and 8 layers at XS or S) | used to turn BPC into an *effective compute multiplier* (section 6) |

### Fair treatment

- **Tuning:** the learning rate is swept over 3 values at XS for each family (plain, SpaceByte-style, PlanSpell), with 1 seed. The best value is reused at S. No other per-model tuning.
- **Training setup:** the same optimizer, schedule, batch size, number of bytes and data order for every model.
- **Seeds:** every seed is reported, not just the mean.

### What counts as an effect (*provisional*; confirm the noise floor in E0)

- **Confirmatory (S):** the mean difference over 3 seeds must be at least the larger of 0.01 BPC and twice the seed-to-seed standard deviation, **and** all 3 seeds must point the same way.
- **Screening (XS):** a variant advances if it is at least 0.005 BPC better, or if it is within noise and uses less compute.
- **Labelling:** each result is labelled *confirmatory* (hypothesis and threshold written before the run) or *exploratory*.
- **Freezing:** once E0 is done, freeze the thresholds and this specification in a protocol file. Log every later change as a deviation.

### Instruments (build once in E0)

- **Per-byte cost dump:** `−log2 q(x_t)` for every validation byte, saved per run, so every class breakdown is free afterwards.
- **Byte-class tagger:** a deterministic state machine. Each byte gets exactly one class:
  - `markup` (inside `<…>`, `&…;`, `{{…}}`, `[[`/`]]`, and `'''` runs);
  - `word-1` (first byte of a letter-and-digit run);
  - `word-2`;
  - `word-3+`;
  - `space-like`;
  - `digit`;
  - `non-ASCII`.
- **Event log:** every plan event and re-plan, with the trigger value, `k`, `Λ`, and the plan readout's top 3 guesses.
- **Repeat flag:** whether the current word appears in the preceding 512 bytes. This defines the "copyable" subset.
- **Wrong-plan flag:** at a plan event, whether the readout's top-1 guess for the next 3 bytes differs from the real bytes.

---

## 5. Experiments, block by block

Each experiment follows the same layout: **question**, **why it might hold**, **what we change**, **controls**, **what we measure**, **pass rule**, and **if it fails**.

### E0. Infrastructure and noise floor (all blocks)

- **Question:** can the numbers be trusted?
- **What we do:**
  1. **Leak test:** for every model variant, change bytes after position `t` at random and check that the outputs at positions up to `t` are **exactly the same**. Run it in both training mode (two passes) and exact evaluation mode.
  2. **Valid distribution:** check that every output sums to 1 within 1e-5, with no NaN values.
  3. **Real compression check:** drive a simple arithmetic coder with B0-XS over 1 MB of validation text and confirm that the compressed size is within 0.5% of the summed bits.
  4. **Compute counter:** check the FLOP counts against a profiler on one forward pass.
  5. **Noise floor:** B0-XS with 5 seeds and B0-S with 3 seeds give the seed-to-seed standard deviation at each scale.
  6. **Throughput:** measure real time per run and replace the estimates in section 7.
- **Pass rule:** all checks pass. **Stop if not:** no later result counts until they do.

### E1. Premise: where do the bits go, and where is the room? (trunk, motivation)

- **Question:**
  - **E1a:** are the bits concentrated at word starts?
  - **E1b:** is the *room for improvement* concentrated there?
- **Why it might hold:** the deep dive, section 3; SpaceByte's motivation.
- **What we measure:**
  - **E1a:** the share of bits in each byte class for B0-S, and the bits at positions k = 1, 2, 3, … within a word. Concentration ratio for word-1 = (word-1 share of bits) / (word-1 share of bytes).
  - **E1b:** headroom per class = bits(B0-S) − bits(S2), the 12-layer model. Report each class's share of the headroom against its share of the bytes.
- **Pass rule (*provisional*):**
  - the word-1 concentration ratio is at least 2; **and**
  - word-1 plus space-like bytes take a larger share of the headroom than of the bytes.
- **If it fails:**
  - If headroom is spread evenly, extra compute at boundaries has little to buy. Expect only a compute-efficiency result and lower the priority of E3–E10.
  - If word-3+ shows almost no headroom, drop the "cheaper spelling" claim (deep dive, section 12, item 1) before testing it.

### E2. Does a plain transformer already plan? (motivation for the plan slot)

- **What we do:** freeze B0-S and fit linear probes at each layer, at plan-event positions, that predict:
  - the next 1, 2 and 3 bytes;
  - the next word's ID among the 4,096 most common training words, plus "other".
- **What we measure:** probe accuracy and probe cross-entropy per layer.
- **How to read it:**
  - High accuracy in the middle layers means the baseline already plans. Gains must then come from levers L1 and L2, not from having a plan at all.
  - The same probes on PlanSpell's `z` are run in E4.
- Exploratory. There is no pass or fail; it helps interpret E3 and E4.

### E3. Stage A against the baselines (verbal tick + intuition tick, all together)

- **Question:** do boundary plans beat a plain transformer at equal compute? Do they beat SpaceByte-style?
- **Runs:** PlanSpell-A (D1–D7, no re-plans) against B0, B1-F, B1-P, B2 and B3, at S scale with 3 seeds.
- **Hypotheses (confirmatory):**
  - **H3a:** PlanSpell-A beats B1-F.
  - **H3b:** PlanSpell-A beats B2. The gain is not just the auxiliary loss.
  - **H3c, expected to fail:** PlanSpell-A beats B3. This is listed so that a tie is read correctly: Stage A then reproduces SpaceByte and does not add to it.
- **Also report:** BPC against B1-P, and the per-class table.
- **If H3a fails:** the deep dive's own rule applies: later stages will not rescue the idea. Only E9 (does surprise-triggered re-planning help at all?) is still worth a screening run, on top of B3.

### E4. Plan slot: is the channel alive, and what does it hold? (z, verbal tick)

- **Question:** does the intuition tick use `z`, and does `z` encode the upcoming word?
- **What we do, at evaluation only, on PlanSpell-A at S scale:**
  - **Zero:** replace every `z` with `z_0`.
  - **Shuffle:** give each event the `z` from another random event.
  - **Probes:** the E2 probes on `z`, and on the trunk state `h_b` at the same position.
- **What we measure:** the BPC increase per class; probe accuracy on `z`, on `h_b`, and on the matching layer of B0.
- **Pass rule (*provisional*):**
  - zeroing `z` raises BPC by at least 0.05 (the channel is alive); **and**
  - the next-2-byte probe on `z` scores at least 5 points higher than the same probe on `h_b`. The verbal tick must add something; otherwise `z` is only a copy of the trunk state.
- **If it fails:**
  - **Dead channel:** see E8.
  - **`z` no better than `h_b`:** the verbal tick is acting as an extra layer, not a planner. Any gain is lever L1 only.

### E5. Intuition tick: does it spell *from the plan*? (intuition tick, mechanism)

- **Question:** the design says spelling is "checking, not guessing". If that is true, the bytes the model writes should follow `z`.
- **What we do, at evaluation only:**
  - **Transplant:** take pairs of events (b, b′) whose next words w ≠ w′, both at least 3 letters long. Put `z_b′` in place of `z_b`. Then:
    - measure `log2 q(w′ | context_b, z_b′) − log2 q(w′ | context_b, z_b)`, with the bytes of w′ fed in as the text;
    - greedy-decode the next word at b and count how often it becomes w′.
  - **Same word, other context:** use the `z` from another event that was followed by the *same* word w. If the plan encodes the word, word-2 and word-3+ costs should hardly change.
- **Pass rule (*provisional*):**
  - the median transplant gain for w′ is at least 2 bits;
  - greedy decoding produces w′ at least 25% of the time (against about 0% with the original `z`);
  - the same-word swap costs less than a quarter of what the different-word swap costs.
- **If it fails:** the intuition tick is predicting from the trunk and treats `z` as a weak hint. The plan-then-spell story does not describe this model, even if BPC is good.

### E6. Is the word the right unit? (plan event placement, lever L1)

- **Question:** is the gain due to *word boundaries*, or would extra compute anywhere at the same rate do as well?
- **Variants (screen at XS with 2 seeds; confirm the best two at S):**
  - D1, the SpaceByte rule (default);
  - D1b, every space-like byte;
  - every k-th byte, with k equal to the mean D1 patch length (MegaByte-like);
  - random positions at the D1 rate;
  - **C-fresh:** a plan at every byte, which is the information upper bound and costs more compute.
- **What we measure:** BPC against FLOPs for all variants, and the per-class table.
- **Expected order:** C-fresh ≤ D1 ≈ D1b < every k-th < random, in BPC (lower is better).
- **Pass rule:** D1 beats both every-k and random at equal FLOPs.
- **How to read it:**
  - If C-fresh is much better than D1 at only a little more compute, boundaries are too coarse. That supports re-planning (E9).
  - If random ≈ D1, the gain is extra depth, not planning.

### E7. Trust signal (overconfidence protection)

- **Question:** does trust lower the cost of trusting a wrong plan?
- **Variants (XS, 2 seeds; confirm at S if the effect is above screening noise):**
  - no trust;
  - the deep-dive version (distance decay);
  - D5 features;
  - D5 without `Λ`.
- **What we measure:**
  - overall BPC;
  - BPC on **wrong-plan words**, using the flag from section 4;
  - the 95th and 99th percentile of per-byte cost;
  - calibration error on word-2 and word-3+ bytes.
- **Hypothesis:**
  - overall change is small (under 0.01);
  - **on wrong-plan words**, D5 lowers BPC by at least 0.05 and lowers the 99th-percentile cost.
- **If it fails:** the intuition tick already works out reliability from `z`. Drop trust (it is a bias with no measurable effect).

### E8. Auxiliary loss and the dead channel

- **Variants:**
  - none;
  - annealed (D7);
  - constant `α`;
  - B2 (the same heads on the baseline).
- **What we measure:**
  - BPC;
  - the E4 zero-`z` sensitivity;
  - probe accuracy on `z` over the course of training.
- **Hypothesis:** with no auxiliary loss, the channel is weaker (smaller zero-`z` effect). After annealing, final BPC is no worse than with a constant loss.
- **How to read it:** if B2 closes most of the gap between B0 and PlanSpell-A, the gain is multi-byte prediction training (lever L3), not the architecture.

### E9. Re-planning and its trigger (Stage B: the main new claim)

- **Question:** does thinking again mid-word, **after a surprise**, help more than thinking again where the model *expected* uncertainty, or at random?
- **What we do:** start from PlanSpell-A. Add re-plans at an extra rate ρ ∈ {2%, 5%} of bytes. Screen at XS with 2 seeds, then confirm the best trigger and ρ at S with 3 seeds.
- **Triggers, all at the same ρ:**
  - **T-plan:** plan surprise σ_t (D4);
  - **T-model:** the main model's surprise, `−log2 q(x_t)`;
  - **T-entropy:** the predicted entropy of the next byte (BLT-style, does not look at x_t);
  - **T-random:** random positions;
  - **T-2nd:** always at the second byte of a word (fixed position).
  - All five crossed with old-z input off or on.
- **Within-model counterfactual:**
  - Take the best model.
  - At evaluation, turn off the re-plans it would have made.
  - Measure the cost of the rest of the word with and without them.
  - This isolates what the re-plan contributes from what training did to the rest of the model.
- **Diagnostics:**
  - **Re-plan precision:** the share of re-plans on wrong-plan words.
  - **Training/evaluation mismatch:** the gap between two-pass and exact evaluation.
- **Hypotheses (confirmatory at S):**
  - **H9a:** T-plan or T-model beats PlanSpell-A at matched FLOPs.
  - **H9b:** the best realized-surprise trigger beats T-entropy and T-random at the same ρ. **This is the cleanest test of what PlanSpell adds to BLT and SpaceByte.**
- **If it fails:**
  - **H9a fails:** a fixed boundary schedule is enough.
  - **H9b fails, but H9a passes:** extra compute helps, but the trigger does not matter. The "awareness" idea reduces to "a bit more compute".

### E10. Learned awareness policy (Stage C)

- **Question:** does a learned gate beat the best hand rule from E9 at the same fire rate?
- **What we do:** D9, with the penalty λ swept to give fire rates that match ρ ∈ {2%, 5%, 10%}. Compare with the E9 rule at each rate.
- **What we measure:**
  - BPC against FLOPs (Pareto curve);
  - fire rate by byte class;
  - fire rate over training (collapse means a rate stuck near 0% or 100% of bytes that are not events);
  - the gap between the soft gate and the hard gate at evaluation.
- **Pass rule:** the learned gate is on or below the E9 rule's Pareto curve at two or more of the three rates, and the soft/hard gap is under 0.01 BPC.
- **If it fails:**
  - **Collapse:** adjust the schedule once (a logged deviation), then stop.
  - **No gain over the rule:** keep the rule. It is simpler and easier to read.

### E11. Steered attention (verbal tick retrieval)

- **Ambiguity resolved:** "steering" only means something when there is more than one verbal tick per event. So the verbal tick is given 2 ticks.
- **Variants:**
  - 1 tick;
  - 2 ticks, with tick 2's query computed from tick 1's output (**steered**);
  - 2 independent ticks with separately learned queries and the same FLOPs (**unsteered control**).
- **What we measure:** BPC overall and on the **repeat** subset compared with the non-repeat subset; the attention-to-earlier-copy rate (how much tick 2 looks at the earlier copy of the word).
- **Hypothesis:** steering helps on the repeat subset by at least 0.02 BPC more than the unsteered control does.
- XS only unless the screen passes.

### E12. A plan carried across words, and neuron history (lever L2; exploratory, last)

- **Question:** does a recurrent plan state help beyond depth?
- **Variants, all with matched parameters:**
  - no recurrence;
  - V-rec (the verbal tick attends over earlier plans);
  - a GRU over plan events;
  - neuron history: each verbal neuron keeps its last M = 4 values *at past events*, read by a small per-neuron MLP. This is the CTM idea moved to the word timescale, because one tick per event leaves no within-event history.
- **What we measure:**
  - BPC at matched FLOPs;
  - the gain as a function of position within the window (recurrence should help more later in the window);
  - training throughput, because V-rec runs one event at a time.
- **Pass rule:** neuron history must beat the matched GRU to support the CTM-specific claim (deep dive, section 6.7).

---

## 6. Adding it up: each block's share of the compression

Raw BPC differences are hard to compare when FLOPs differ. Every model is therefore reported on three views.

### 6.1 Effective compute multiplier

Fit BPC against log(FLOPs per byte) for the B-curve plain models. For any model M, its **effective compute multiplier** is:

> the factor by which a plain transformer's compute would have to grow to reach M's BPC.

The rest of this section reports the multiplier together with raw BPC.

### 6.2 The ladder: one block at a time

| Step | Model | Block added |
|---|---|---|
| L0 | B0 | n/a |
| L1 | + verbal tick at D1 events, no auxiliary loss, no trust | plan slot (L1/L2) |
| L2 | + auxiliary loss | training bias (L3) |
| L3 | + trust (D5) | trust |
| L4 | + re-plan, best rule from E9 | re-planning |
| L5 | + learned awareness (E10) | policy |
| L6 | + steered attention (E11), if it passed screening | retrieval |
| L7 | + plan memory or neuron history (E12), if it passed | recurrence |

Each step reports ΔBPC, the Δ multiplier, ΔFLOPs and the per-class ΔBPC.

### 6.3 Leave one out

Starting from the full model, remove one block at a time, to show interactions the ladder misses. For example, trust might matter only when re-planning is present. Where the ladder Δ and the leave-one-out Δ for a block differ by more than the noise threshold, report it as an interaction.

### 6.4 Does each block's gain look as designed?

A block can lower BPC for the wrong reason. Each block is designed to help in a particular place, so its gain should appear there. If the gain appears somewhere else, the block is not working as designed, even if BPC improves.

| Block | Where the gain should appear | Where the gain would be suspicious |
|---|---|---|
| Verbal tick | word-1 and word-2 | evenly across all classes, which suggests it is acting as extra depth (check E6 random) |
| Auxiliary loss | word-1, plus a larger zero-z effect (E4) | B2 shows the same gain |
| Trust | the wrong-plan subset and the 99th-percentile cost | the average on easy words |
| Re-plan | the bytes after a re-plan on wrong-plan words (E9 counterfactual) | bytes far from any re-plan |
| Awareness | the FLOPs axis at equal BPC | BPC with FLOPs unchanged |
| Steering | the repeat subset | the non-repeat subset |
| Recurrence | later in the window, longer-range classes such as markup nesting | position-independent |

A block is credited as **working as intended** only if:

- its ladder gain passes the effect threshold; **and**
- at least half of its gain falls on its "should appear" classes.

---

## 7. Order, decision gates and cost

```
E0 infrastructure, noise floor, LR sweep ──► E1 premise, E2 probes
                                              │
                         gate G1: does E1 pass? ── no ──► report; at most E3 as an efficiency study
                                              │ yes
                              E3 Stage A vs baselines (S, 3 seeds)
                                              │
                         gate G2: H3a? ── no ──► E9 screen on top of B3 only, then stop
                                              │ yes
               E4 / E5 mechanism (eval only, cheap) + XS screens: E6, E7, E8, E9, E11
                                              │
                     confirm survivors at S: E9 (H9a, H9b), then E10
                                              │
                         E12 (if budget remains) ──► ladder + leave-one-out ──► test set, once
```

### Estimated cost on the M1 (replace with E0 measurements)

| Block of work | Runs | Est. hours |
|---|---|---|
| E0: checks, B0-XS ×5, LR sweep 3 families × 3 learning rates at XS | 14 XS | ~2.5 |
| E1/E2: S2 ×1, probes | 1 S2 + probes | ~2.5 |
| E3: B1-F, B1-P, B2, B3, PlanSpell-A × 3 seeds (B0-S seeds come from E0) | 15 S | ~16 |
| E4/E5: evaluation only | n/a | ~1 |
| XS screens: E6 (5), E7 (4), E8 (3), E9 (5 triggers × 2 rates × 2 old-z), E11 (3), with 2 seeds | ~70 XS | ~12 |
| S confirmations: E9 best + E10 at 3 rates, 3 seeds | ~12 S | ~13 |
| E12: 4 variants at XS, 2 seeds | 8 XS | ~2 (V-rec slower) |
| Ladder / leave-one-out reuse earlier runs plus about 4 new S runs | 4 S | ~4.5 |
| **Total** | | **~54 h** |

That is more than a 36-hour budget like the one used in the CTM study. If the budget is similar, cut in this order:

1. E12;
2. E11;
3. old-z variants in E9;
4. ρ = 2% in E9;
5. B1-P from 3 seeds to 1.

Never cut the seeds in E3 or the controls in E9: they carry the main claims.

---

## 8. Decisions left open

1. **Compute budget.** The full plan needs an estimated 54 hours of Mac time. A budget is needed to fix the cut list before the protocol is frozen.
2. **Should E3 be a stopping gate?** The plan treats H3a as a gate. If the main interest is the realized-surprise trigger (H9b), the plan can be reordered to test E9 on top of B3 first. That would be cheaper and aimed straight at what is new.
3. **Code.** `src/model_stage_a.py` should be brought in line with section 2 (fixes 1–8 in section 3) and given the E0 checks before any training.
