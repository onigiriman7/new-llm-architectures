# PlanSpell v2: test plan

> **Superseded (2026-12-02):** replaced by [SESSIONS.md](../../docs/SESSIONS.md).

Tests for the design in [design_v2.md](design_v2.md). This replaces sessions 3–5 of [first_test.md](../1_first_design/first_test.md) and the v1 plans ([analysis_and_experiments.md](../1_first_design/analysis_and_experiments.md), [pilot_plan.md](../1_first_design/pilot_plan.md)). The results of sessions 1 and 2 are kept as T0.

> **Status:** T0 done. T1 onward not run. Thresholds below are written before the runs; changes after a run are logged as deviations.

---

## 1. From the goal to the hypotheses

**Goal:** fewer bits per byte on enwik8 than a plain transformer that uses the **same compute per byte**.

PlanSpell v2 gives every byte one extra unit of compute, as a plain transformer with one more layer would. The difference is that awareness chooses, byte by byte, whether that unit goes to perception (P), intuition (I) or reasoning (R). So it can only win if three things hold, in order:

1. **Different bytes need different kinds of extra work.** If one kind is best everywhere, there is nothing to allocate.
2. **The right kind can be predicted one tick ahead** from what the model has seen so far.
3. **A learned awareness actually finds it,** and its memory, plan candidates and curriculum each help.

Each test checks one link. A failure stops the links after it, so nothing expensive is built before the cheaper evidence says it can pay.

| # | Hypothesis | Test | Status |
|---|---|---|---|
| T0 | Extra depth pays on later letters; the bytes after a surprise are where extra work pays | Sessions 1–2 | **Done:** later letters 83% of savings; surprise sites 1.98× random |
| H1 | Results are stable enough to build on (noise and training length) | T1 | Next |
| H2 | Different bytes want different kinds of extra work, and that is predictable | T2 | Pending |
| H3 | Learned awareness beats every fixed or rule-based allocation at equal compute | T3 | Pending |
| H4 | Awareness's memory helps it choose | T4 | Pending |
| H5 | Several plan candidates beat a single rebuilt plan | T5 | Pending |
| H6 | Learning in the order read, shadow, reason beats learning everything at once | T6 | Pending |
| H7 | It holds at a larger size and on the test set | T7 | Pending |

## 2. Rules for every test

- **Data:**
  - enwik8 (90M bytes train / 5M validation / 5M test);
  - validation split into dev-A (fitting) and dev-B (reporting);
  - the **test set is used once, in T7.**
- **Equal compute:**
  - every compared model is matched in **evaluation FLOPs per byte** within ±3% (measured), except the plain-model curve, which spans compute on purpose;
  - training FLOPs are reported alongside.
- **Seeds:** 3 per configuration unless stated. Every seed is reported. Comparisons between variants share seeds (paired).
- **An effect counts** if the mean difference is at least the larger of 0.01 bits per byte and twice the seed-to-seed spread (SD), **and** every seed points the same way.
- **Before each test:**
  - the leak test passes for every new model;
  - the analysis script is committed before it is run on results.
- **After each test:** a plain-language write-up (what we looked for, why, how, results).

## 3. The tests

### T1: Is the base stable enough to build on?

- **Why first:**
  - Session 1's models were undertrained (about 2.2 bits per byte; well-trained models reach about 1.1).
  - Seeds differed by up to 0.14.
  - At that noise level no 0.01 effect can be seen, and "where extra work pays" may change as the model learns.
- **Runs:** plain 4-layer ×3 and 6-layer ×2 at **4× the training** (80M bytes).
- **Measures:**
  - seed SD at 80M, against 20M;
  - sessions 1 and 2 re-run on the new models, to see whether the payoff moves toward word starts and plans as training goes on;
  - the learning curves.
- **Decision:**

| Result | Next |
|---|---|
| 4-layer SD at 80M ≤ 0.005 | Use 80M bytes per run on the M1 for T2–T6 |
| SD between 0.005 and 0.015 | Use 5 seeds instead of 3, or move to a rented GPU (your call) |
| SD > 0.015 | Training is still too short. Move to a GPU before T2 |

- **Cost:** about 4.4 hours on the M1.

### T2: Do different bytes need different kinds of extra work? (premise for awareness)

- **Why before building awareness:** it uses only **fixed-focus** models, which T3 needs as controls anyway. If they show no room for allocation, awareness is not built.
- **Runs:** the v2 model with the focus **fixed**, 3 seeds each:
  - **always-P:** every byte gets the extra perception read;
  - **always-I:** every byte gets the extra intuition block;
  - **always-R:** every byte gets a reasoning update. This is also the v1 "fresh plan at every byte".
  - **Plus** plain 5-layer ×3, which joins the plain 4- and 6-layer models on the compute curve.
- **Measures on dev-B:**
  - **Oracle room for allocation:** for each seed, pick at every byte whichever fixed model paid the fewest bits. The gain over the best single fixed model is the most any allocator could get.
  - **Noise control:** do the same with the three seeds of the *best* fixed model. This gain comes from luck alone, because picking the minimum of noisy numbers always looks good.
  - **Real room = oracle gain − noise gain.**
  - **Predictable room:**
    - Train a small classifier on dev-A that picks which fixed model to use for byte t+1. It uses only information up to byte t:
      - each model's recent surprise and uncertainty;
      - the byte type;
      - the position in the word.
    - Apply it on dev-B and score the bits paid.
    - This approximates what awareness could learn.
  - **Which role wins where:** the share of bytes where each role is best, by byte type and position in the word.
  - **Does any role beat a plain extra layer?** Each fixed model against plain 5-layer.
- **Decision (pre-registered):**

| Result | Answer | Next |
|---|---|---|
| Real room ≥ 0.03 **and** predictable gain ≥ 0.01 bits per byte | **Yes** | Build awareness (T3) |
| Real room ≥ 0.03, predictable gain < 0.01 | **Room exists but is hard to predict** | T3, but with memory as the main focus |
| Real room < 0.03 | **No** | Allocation cannot pay at this scale. Stop, or scale up |

- **Caveat:** switching between separately trained models is not the same as one model switching units, because each model's earlier states differ. T2 says whether allocation *could* pay; T3 says whether it does.
- **Cost:** 12 runs. About 11 hours on the M1 at 80M bytes, or about 3 hours at 20M (noisier). Hardware is decided after T1.

### T3: Does a learned awareness beat fixed and rule-based allocation? (main test)

- **Runs,** all at equal evaluation compute, 3 seeds each:

| Model | Allocation |
|---|---|
| **PlanSpell v2** | learned awareness with full memory, M = 4 candidates, all-at-once training |
| Best fixed (from T2) | the same unit at every byte |
| Random | the same share of P, I and R as the learned model, placed at random |
| SpaceByte rule | R after spaces and punctuation, I elsewhere |
| After-first-letter rule | R after the first letter of each word, I elsewhere (suggested by sessions 1–2) |
| BLT rule | R where the forecast uncertainty is high, I elsewhere, at the learned model's R share |
| Plain curve | 4, 5 and 6 layers (from T1 and T2) |

- **Hypothesis H3 (confirmatory):** PlanSpell v2 beats the best fixed model, random allocation, and every rule allocator, and lies below the plain curve at its compute.
- **Diagnostics:**
  - the share of each focus by byte type and position in the word;
  - agreement with T2's oracle choices;
  - how often the focus switches;
  - the gap between soft and hard choice;
  - collapse (one focus used more than 95% of the time).
- **If H3 fails:**
  - **Loses to a rule:** a fixed rule is enough. Report which one.
  - **Loses to best fixed:** allocation does not help even with room for it, so awareness is failing to learn. Check T2's predictable gain.
  - **Collapse:** one rerun with a slower temperature schedule (declared now), then stop.
- **Cost:** 18 runs. Screen first at 1 seed (6 runs), then confirm with 3 seeds only if PlanSpell v2 leads the screen. About 6–18 hours depending on hardware.

### T4–T6: Which parts of awareness and training matter? (only if T3 passes)

All run against the T3 PlanSpell v2 model, with the same seeds.

| Test | Hypothesis | Variants | Win condition |
|---|---|---|---|
| **T4 memory** | Memory helps awareness choose | no memory (current signals only); short-term only; full (from T3) | Full beats no memory. Short-only shows how much the long-term memory adds |
| **T5 candidates** | Switching between candidate plans beats rebuilding one plan | M = 1 vs M = 4 (T3) | M = 4 wins, *and* switches happen where the plan was wrong |
| **T6 curriculum** | Read, then shadow, then reason beats learning all at once | staged (30/30/40%); all-at-once (T3); reversed order | Staged beats both. Beating only all-at-once means staging helps but the order may not matter |

- **Diagnostics for T6:** learning curves for each part's share of focus over training, and BPC at each phase boundary.
- **Cost:** 5 new configurations × 3 seeds = 15 runs.

### T7: Larger size and the test set

- **Runs:** the best configuration and the strongest control from T3, at the S scale (d = 256), on a GPU if T1 sends us there.
- **The test set** is scored once, for those two models only.
- **Write-up** with each part's contribution, measured as how much more compute a plain transformer would need to match it.

## 4. Order and gates at a glance

```
T0 sessions 1–2 (done) ─► T1 noise and length ─┬─ SD too high ─► GPU decision ─┐
                                                └─ stable ─────────────────────┴─► T2 room for allocation
                                                                                     ├─ no ─► stop or scale
                                                                                     └─ yes ─► T3 learned awareness
                                                                                                 ├─ fails ─► report which rule or fixed unit wins
                                                                                                 └─ passes ─► T4 memory · T5 candidates · T6 curriculum ─► T7
```

## 5. What each test costs and what it buys

| Test | M1 time (est.) | What we know afterwards |
|---|---|---|
| T1 | ~4.4 h | Whether M1-scale runs are trustworthy, and how long to train |
| T2 | ~3–11 h | Whether allocation can pay at all, and which role wins where |
| T3 | ~6–18 h | Whether learned awareness is the right allocator: the main claim |
| T4–T6 | ~15–30 h | Which parts of awareness and training matter |
| T7 | GPU | Whether it holds at a larger size; the test-set number |

T2 onward probably needs more than an M1 can do in reasonable time. The hardware decision falls naturally at the end of T1.
