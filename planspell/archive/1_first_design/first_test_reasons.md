# First test: why it could work or fail, and how we will tell

> **Partly superseded (2026-12-02):** written for the v1 minimal model. The diagnostics still apply to the matching parts of [MODEL.md](../../docs/MODEL.md).

Companion to [first_test.md](first_test.md). A pass or fail on H1 and H2 says *what* happened. This document lists the possible reasons *why*, what each reason would look like in the data, and which measurement catches it. Every measurement listed here is built into the first test, so after one round of runs we can say not just "it failed" but "it failed because …".

> Only H1 and H2 (and H1b, H2b) are confirmatory. Everything here is **diagnostic**: exploratory, used to explain results and plan the next step. The rough thresholds below are guides, not pass rules.

---

## Contents

1. [The two levels, in one line each](#1-the-two-levels-in-one-line-each)
2. [Level 1: boundary compute](#2-level-1-boundary-compute)
3. [Level 2: surprise-triggered re-plans](#3-level-2-surprise-triggered-re-plans)
4. [Reasons that affect both levels](#4-reasons-that-affect-both-levels)
5. [What to log, in one list](#5-what-to-log-in-one-list)
6. [Reading the results: a diagnosis guide](#6-reading-the-results-a-diagnosis-guide)

---

## 1. The two levels, in one line each

- **Level 1 (SB):** 5 extra layers that run only at word boundaries, read by every byte of the following word, should beat 1 extra layer that runs at every byte. Both cost the same.
- **Level 2 (PS):** the same model plus re-plans at the 5% of mid-word bytes that surprised the model most, should beat re-plans placed at random or where the model *expected* uncertainty.

---

## 2. Level 1: boundary compute

### Reasons it could work

| # | Reason | What we would see if it is true | How we measure it |
|---|---|---|---|
| W1 | **Bits and room to improve sit at word starts.** The first byte of a word is hard, and a deeper model predicts it better. | The plain-model depth curve (B4 → B6) improves most on word-1 bytes. SB's gain over B5 is largest on word-1 and word-2. | **Headroom map** from the B4, B5 and B6 dumps: bits saved per byte class. **Per-class ΔBPC** for SB against B5. |
| W2 | **Deep work done once, reused for the whole word.** Interior bytes get access to 5 deep layers they could not afford on their own. | SB also gains on word-2 and word-3+. Zeroing the plan hurts interior bytes, not only the first one. | **Zero-plan damage by position in word** (k = 1, 2, 3, 4+). |
| W3 | **Word-level attention.** The plan stack attends over earlier *words* (event states), so it can easily pick up a word that appeared earlier, or the usual next word after a phrase. | The gain is larger on words that already appeared in the previous 512 bytes (the repeat subset). | **ΔBPC on repeat vs non-repeat words**, SB against B5. |
| W4 | **More parameters at the same compute.** SB has 9 layers of weights but uses about 5 per byte. It may win simply by storing more. | SB also beats B5 when its events are placed at random (SB-rand). | **SB-rand**, with the same parameters and compute but random event positions. If SB ≈ SB-rand, the gain is extra parameters, not word boundaries. |

W4 is a real gain but not PlanSpell's claim. That is why SB-rand is a required run (H1b).

### Reasons it could fail

| # | Reason | What we would see | How we measure it |
|---|---|---|---|
| F1 | **The premise is false on enwik8 at XS.** The room for improvement is not at word starts; much of the text is markup, numbers and names. | The headroom map shows word-1 taking no more of the headroom than its share of bytes. The **D1 lift** (word-1's share of headroom divided by its share of bytes) is under about 1.2. | Headroom map and D1 lift, from the plain-model dumps. These come free with the B4–B6 runs. |
| F2 | **The trunk is too shallow.** SB has 3 layers plus a spelling layer at every byte; B5 has 5. Bytes that need per-byte depth lose more than word starts gain. | SB is *worse* than B5 on word-3+, markup and digits, and better on word-1 only. The sum is negative. | **Signed per-class ΔBPC** for SB against B5. The pattern "gains on word-1, losses elsewhere" means F2. |
| F3 | **Dead channel.** Training finds it easier to ignore the plan and rely on the trunk. | Zeroing the plan barely changes BPC (under 0.02). The plan's contribution to the spelling layer's input stays small throughout training. | **Zero-plan ΔBPC**, plus a **plan-usage ratio** logged every 500 steps: `‖W_z·z‖ / ‖h‖` at the spelling layer, and the gradient norm reaching the plan stack. |
| F4 | **The plan only helps the first byte.** It is used like an extra layer for one byte, then goes stale. | The zero-plan damage is all at k = 1 and almost nothing at k ≥ 2. | Zero-plan damage by k. Level 1 can still pass this way. It means a plan that lasts the word is not needed. |
| F5 | **Events land in the wrong places.** Markup produces many events where bytes are already cheap; long tokens (URLs, numbers, non-Latin runs) get none. | A large share of events falls inside markup, and SB gains little there. Long event-free stretches show losses. | **Event rate per class**, **gain per event per class**, and **ΔBPC against distance since the last event**. |
| F6 | **Word summaries are too thin.** The plan stack sees each earlier word only as the trunk state at the space after it. After 3 layers, that state may not encode the word well. | Small gains on word-1 and the repeat subset, even though the channel is used. | **Linear probe:** from the trunk state at an event, predict the previous word's last 3 bytes. Evaluation only, about 5 minutes. Low accuracy (under about 50%) points to F6. Fix later: let the plan stack read byte states (P5's A1-bytes). |
| F7 | **Undertrained.** Hierarchical models may need more data to catch up; 20M bytes may stop too early. | SB's gap to B5 is still shrinking at the end of training. | **Learning curves:** validation BPC every 10% of training for all runs. If the SB − B5 gap shrinks by more than 0.01 over the last 30% of training, mark the verdict **inconclusive (undertrained)**, not a fail. Pre-declared extension: continue SB and B5, seed 0 only, to 40M bytes. |

---

## 3. Level 2: surprise-triggered re-plans

### Reasons it could work

| # | Reason | What we would see | How we measure it |
|---|---|---|---|
| W5 | **Correction.** A surprising byte means the word guessed at the boundary was wrong. A new plan that has seen that byte is a better guess for the rest of the word. | Re-plans fire mostly at k = 1–2 in prose words. Turning re-plans off at evaluation raises the cost of the bytes after each re-plan, most of all when the first byte was expensive. | **Re-plans-off counterfactual:** the extra bits on the bytes after each re-plan, up to the next event, with re-plans suppressed. Split by k and by the cost of the word's first byte. |
| W6 | **Better segmentation.** Surprise marks the start of a unit the boundary rule misses: parts of compound words, `CamelCase`, markup tokens, digits after letters, starts of non-Latin runs. | Re-plans fire deep inside long tokens and in markup or non-ASCII text, and the gain is concentrated there. | **Where re-plans fire:** a histogram by byte class and by k, and the counterfactual gain per site type. W5 and W6 can both be true; this shows the mix. |
| W7 | **Realized surprise carries more information than predicted uncertainty.** Surprise uses the byte that actually arrived, while expected uncertainty uses only the forecast. High expected uncertainty also sits mostly at boundaries, which already have plans. | PS-ent's re-plans pile up right next to events (k = 1) and give little gain; PS's re-plans spread over the word. | **Site histograms for all three triggers**, and the **share of re-plans within 1 byte of an event**. Re-plans are only allowed at bytes that are not events (a design rule in [first_test.md](first_test.md)), so they cannot duplicate an event outright, but they can still sit right after one. |

### Reasons it could fail

| # | Reason | What we would see | How we measure it |
|---|---|---|---|
| F8 | **Surprise is mostly noise.** The most surprising bytes are names, numbers and IDs. What follows them is just as unpredictable, so there is nothing to recover. | Re-plan sites are dominated by digits, rare names and non-ASCII. The counterfactual gain per re-plan is close to 0 there. | Counterfactual gain by **site type**. **Opportunity check** on SB's dump (below). |
| F9 | **The trunk already corrects itself.** The trunk and spelling layer see the surprising byte at every later position anyway. The re-plan adds deep layers but no new information. | The counterfactual gain is small for PS and about the same as PS-rand's. | **Re-plans-off counterfactual for PS and PS-rand side by side.** |
| F10 | **The trigger is a poor surprise signal.** It comes from a linear head on the 3-layer trunk, which is surprised by things the full model expected. | The trigger's costs and the full model's costs agree only weakly. Many re-plans fire where SB was not surprised. | **Rank correlation** (Spearman) between `c_trunk(t)` and SB's final cost `c(t)`. **Precision:** the share of PS re-plan sites where SB's own cost is in its top 5%. Under about 50% points to F10. |
| F11 | **The model learns to ignore re-plans.** Mid-word events are rare in training (5%), so the plan stack may never learn to use them. | Turning re-plans off barely changes BPC, even though sites look sensible. | Re-plans-off counterfactual. Plan-stack **attention share** on re-plan events compared with D1 events. |
| F12 | **Wrong rate.** 5% is too many (wasted compute) or too few (missed chances). | With the threshold changed at evaluation, the gain rises steadily with the rate, or is already flat at 1%. | **Rate sweep at evaluation only:** apply the trained PS (and PS-rand) with re-plan rates of 1%, 2.5%, 5% and 10%, and plot BPC against rate. This involves a distribution shift, so treat it as a direction, not a number. |
| F13 | **The effect is real but too small to detect.** Re-plans add 0.25 layers of compute. The possible gain may be under the 0.01 BPC threshold. | The opportunity check shows a small upper bound. | **Opportunity check, run before reading H2** (below). If the bound is under 0.01 BPC, H2 is labelled **underpowered** in advance and a fail does not count as evidence against the idea. |
| F14 | **PS beats PS-rand only because random re-plans hurt.** A random re-plan throws away a good plan in the middle of a word. Then "beats random" would not show that surprise helps. | PS-rand is worse than SB after adjusting for compute. Turning PS-rand's re-plans off *improves* its BPC. | **PS-rand against SB**, and the **re-plans-off counterfactual for PS-rand**. H2b (PS beats SB beyond its extra compute) guards against this. |

### The opportunity check (for F8 and F13)

This runs on SB's per-byte dump, after SB is trained and **before** reading the PS results:

1. Mark the candidate re-plan sites each trigger would pick at 5% of bytes, among bytes that are not events:
   - top trunk surprise (PS);
   - top trunk entropy (PS-ent);
   - random (PS-rand).
2. For each trigger, add up:
   - **remaining bits:** SB's cost on the bytes after each site, up to the next event, divided by all bytes;
   - **remaining headroom:** the plain-model headroom (B4 → B6) on those same bytes.
3. **Read it as follows:**
   - The remaining headroom at PS's sites is a rough ceiling on what re-plans can recover.
   - If it is under 0.01 BPC, H2 is underpowered.
   - If PS's sites hold no more headroom than random sites, W5 and W7 are unlikely before any PS model is trained.

---

## 4. Reasons that affect both levels

| # | Reason | What we would see | How we measure it |
|---|---|---|---|
| X1 | **Leak.** A future byte reaches a prediction. A plan formed at an event could be used one byte too early. | Too-good results. | **Leak test** on every model, triggers included. **Alignment test:** changing the byte at an event must change the plan used at that event, and changing the next byte must not. **Audit rule:** any gain over 0.1 BPC at XS triggers a code review before the result is read. |
| X2 | **Unfair tuning.** One family is better tuned. | One family's best learning rate lands on the edge of the sweep. | **LR sweep log.** If the best value is at the edge, extend the sweep by one value for that family before the main runs. |
| X3 | **Noise.** Seed variance hides or invents effects. | A large seed-to-seed spread, or a different spread for each family. | **SD per family**, and **paired differences:** PS, PS-ent and PS-rand share the same seed for initialization and data order, so each comparison is made seed by seed. |
| X4 | **Counting compute.** FLOPs say equal, but the comparison is not equal in practice. | FLOPs match, but time per step differs a lot. | Report **FLOPs per byte and wall-clock per step**. The verdict uses FLOPs; wall-clock is reported next to it. |
| X5 | **Calibration.** Hierarchical models can become overconfident, which costs bits on rare events. | SB or PS lose mainly on the costliest 1% of bytes. | **Tail cost:** the mean cost of the worst 1% of bytes for each model, and the **calibration error** (how far stated confidence is from actual accuracy). |

---

## 5. What to log, in one list

**During training, every 500 steps:**
- training loss;
- for SB and PS models: plan-usage ratio and gradient norm into the plan stack;
- event and re-plan rates.

**Every 10% of training:**
- validation BPC on dev-B (for the learning curves).

**After training, per model, on all of validation:**
- per-byte cost `c(t)`;
- trigger-head cost `c_trunk(t)` and entropy `H_trunk(t)`;
- byte class, k (position in word), and the repeat flag;
- event and re-plan positions and types;
- for SB and PS: the extra costs with the plan zeroed (zero-plan);
- for PS models only: the extra costs with re-plans suppressed (re-plans-off).

**Evaluation-only analyses (all from the files above, plus three short probe or eval runs):**
- headroom map and D1 lift;
- per-class ΔBPC;
- zero-plan damage by k;
- repeat-subset gain;
- event-rate and distance analysis;
- word-summary probe (F6);
- re-plan site histograms;
- re-plans-off counterfactuals;
- trigger agreement and precision (F10);
- rate sweep (F12);
- opportunity check;
- tail cost and calibration.

**Storage:** 5M bytes × about 6 float16 fields is about 60 MB per model, about 1 GB in all.

---

## 6. Reading the results: a diagnosis guide

### If H1 fails (SB is not below the plain-model curve)

Check in this order:

1. **X1 (leak/alignment) and X2 (tuning).** Make sure the result is real.
2. **F7 (undertrained).** If yes, the verdict is inconclusive. Run the declared extension.
3. **F1 (premise).** If the D1 lift is under 1.2, boundaries are not where the room is at this scale. Stop or go to the pilot's trigger search (P1).
4. **F3 (dead channel).** If yes, apply the pre-declared auxiliary-loss rerun.
5. **F2 (trunk too shallow).** If yes, the next design moves fewer layers out of the trunk (the P5 split sweep).
6. **F5 and F6 (events in the wrong places, thin summaries).** These point to specific fixes: suppress events in markup, or let the plan stack read byte states.

### If H1 passes but H1b fails (SB ≈ SB-rand)

The gain is W4, more parameters. Word boundaries do not matter at this scale. PlanSpell's "plan per word" story is not supported, even though the model compresses better.

### If H2 fails

Check in this order:

1. **F13 (underpowered).** Read the opportunity check first. If the ceiling is under 0.01 BPC, the result is **underpowered**, not negative.
2. **F10 (poor trigger).** If agreement is weak, the next step is the plan's own surprise (σ in the main plan) as the trigger.
3. **F11 (re-plans ignored).** If yes, try a larger re-plan rate in training, or an auxiliary loss at re-plan events.
4. **F8 or F9 (nothing to recover, or the trunk already corrects).** These are real negatives for the idea. Report them.

### If H2 passes

Before claiming it, check:

1. **F14 (random hurts).** Confirm with H2b and the PS-rand counterfactual that surprise *helps*, not that random *hurts*.
2. **W5 against W6.** Report the mix of correction and segmentation. If it is mostly segmentation, the finding sits close to learned chunking (H-Net) and should be described that way.
3. **F12 (rate).** Use the rate sweep to pick the rate for the S-scale confirmation.
