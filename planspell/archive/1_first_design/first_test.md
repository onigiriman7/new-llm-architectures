# PlanSpell: the first test (does the idea work at all?)

> **Partly superseded (2026-12-02):** sessions 1–2 were run and are kept as session 0 ([results](../../sessions/session_0_depth/RESULTS.md)). Sessions 3–5 are replaced by [SESSIONS.md](../../docs/SESSIONS.md).

This is the first experiment to run, before the design pilots ([pilot_plan.md](pilot_plan.md)) and before the full experiment plan ([analysis_and_experiments.md](analysis_and_experiments.md)). It builds the smallest model that still contains PlanSpell's core idea, compares it with plain transformers at equal compute, and ends in one of three verdicts.

> **Status:** a plan. Nothing has been run. Why each level could work or fail, and the measurement that tracks each reason: [first_test_reasons.md](first_test_reasons.md). Write the thresholds below into a protocol file and commit it before the first training run.

---

## 1. What "works" means

The idea has two layers, and a test that only checks the first can be misleading:

1. **Level 1: thinking harder at word starts pays off.** A model that spends extra compute at word boundaries compresses better than a plain transformer that uses the same compute per byte. This is SpaceByte's published result. Passing it would show that our build works, not that PlanSpell adds anything.
2. **Level 2: thinking again after a surprise pays off.** Adding mid-word re-plans, triggered by the surprise the model just felt, helps more than spending the same extra compute at random places, or where the model *expected* uncertainty (BLT's approach). This is what PlanSpell adds.

The test answers both, in one round of runs.

---

## 2. The minimal model

Everything not needed to test the core idea is left out:

- no trust signal;
- no learned awareness;
- no steering;
- no neuron history;
- no auxiliary loss, unless the plan channel turns out to be dead (see section 6).

The model has four parts:

1. **Trunk:** `n_t = 3` nanoGPT layers at every byte (d=192, ctx 512, learned position embeddings).
2. **Plan events:** bytes where a plan is made. Every model variant has the D1 events: a space-like byte that follows a non-space-like byte (SpaceByte's rule). The variants differ only in the **extra** events they add (section 3).
3. **Plan stack:** `n_v = 5` transformer layers that run **only at events**. They use causal attention over earlier events, and their input is the trunk's state at each event. The output at the last event at or before byte t is the plan used for byte t.
4. **Spelling layer:** one final layer at every byte that reads the trunk's state plus the plan, then outputs a softmax over 256 bytes.

**Trigger head.** The re-plan triggers need a surprise or entropy signal that is cheap and causal. A linear head on the trunk output predicts the next byte. It is trained on its own cross-entropy with **gradients stopped into the trunk**, so it does not change what the trunk learns. Its cost at byte t, `c_trunk(t)`, and its entropy, `H_trunk(t)`, drive the triggers.

**Why this is valid at evaluation time.** The trigger at byte t uses only bytes up to t. A decoder holding the same model can therefore recompute every re-plan decision, so the model's BPC is a real compression rate. The same rule runs in training and in evaluation, so there is no gap between them.

**Compute per byte** is about `n_t + 1 + (event rate) × n_v` layers. With D1 events at about 20% of bytes, that is 3 + 1 + 1.0 = **5 layer-equivalents**. Re-plans at 5% of bytes add 0.25. The exact figures are counted with the FLOP counter and the measured event rates.

---

## 3. The runs (XS scale, 20M training bytes)

| ID | Model | Extra events | Seeds | Tests |
|---|---|---|---|---|
| B4 | plain, 4 layers | n/a | 3 | baseline curve and noise floor |
| B5 | plain, 5 layers | n/a | 3 | baseline curve (about the minimal model's compute) |
| B6 | plain, 6 layers | n/a | 2 | baseline curve |
| SB | minimal model | none (D1 only) | 3 | Level 1 |
| SB-rand | minimal model, but its events are random bytes at the D1 rate instead of D1 events | none | 3 | Level 1 control: same parameters and compute, no word boundaries |
| PS | minimal model | **surprise**: `c_trunk(t)` in the top 5% | 3 | Level 2 (PlanSpell) |
| PS-ent | minimal model | **predicted entropy**: `H_trunk(t)` in the top 5% (BLT-style) | 3 | Level 2 control |
| PS-rand | minimal model | random 5% of bytes | 3 | Level 2 control |

- Re-plans may only fire at bytes that are **not** D1 events, so a re-plan never duplicates an event. "5%" means 5% of all bytes, picked among bytes that are not events.
- PS, PS-ent and PS-rand use the same seeds for initialization and data order, so their comparisons are made **seed by seed**.
- Thresholds for "top 5%" are fixed from a running estimate on training batches, then frozen for evaluation.
- Every run uses:
  - the same data order for a given seed;
  - the same optimizer and schedule;
  - one learning rate, the best of 3 values from a quick sweep, done once for plain models and once for the minimal model (6 short runs).
- **Evaluation:** half of validation (dev-B, the last 2.5M bytes), non-overlapping 512-byte windows. Test is not touched.

### Checks that run on every model before any result is read

- **Leak test:** change bytes after position t; outputs up to t must stay exactly the same, triggers included.
- **Distribution check:** every output sums to 1.
- **Compute counter:** FLOPs per byte for each model, using the event rates measured on dev-B.

### Checks run at evaluation only, on SB and PS

- **Zero plan:** replace every plan with zeros and measure how much BPC rises. This shows whether the plan channel is used.
- **Re-plans off:** in PS, suppress the re-plans at evaluation and measure the BPC on the rest of each word. This isolates what the re-plans themselves contribute.

---

## 4. How results are read

### Baseline curve

Fit BPC against log(FLOPs per byte) using B4, B5 and B6 (all seeds). For each minimal-model variant, report:

- **ΔBPC vs curve:** its BPC minus the plain-transformer BPC the curve predicts at the same FLOPs. Negative is good.
- **Compute multiplier:** how much more compute a plain transformer would need to reach the same BPC.

### What counts as an effect (write these down before running)

- **Noise:** SD = the seed-to-seed standard deviation of B4 and B5.
- **Effect:** a difference counts if:
  - its mean over seeds is at least the larger of 0.01 BPC and 2 × SD; **and**
  - every seed points the same way.

### Hypotheses

- **H1 (Level 1):** SB's ΔBPC vs curve counts as an effect (SB is below the curve).
- **H1b (Level 1, boundaries matter):** SB beats SB-rand. Without this, the gain could come from extra parameters rather than word boundaries.
- **H2 (Level 2, main):** PS beats **both** PS-rand and PS-ent, each comparison counting as an effect. All three use the same compute.
- **H2b (supporting):** PS beats SB by more than the cost of its extra 0.25 layers. That is, PS's ΔBPC vs curve is lower than SB's by at least the threshold.

### Verdicts

| Result | Verdict | Next step |
|---|---|---|
| H1 fails | **Does not work at this scale.** Boundary compute does not beat a plain transformer here | Run the pilot's P1 depth sweep to see whether any trigger has room to help. If not, stop. A larger test would need a GPU |
| H1 passes, H1b fails | **Works, but because of extra parameters.** Word boundaries do not matter at this scale | PlanSpell's plan-per-word story is unsupported. Read H2 anyway, as its own question |
| H1 passes, H2 fails | **Works, but only as known ideas.** The gain is boundary compute (SpaceByte). Surprise-triggered thinking adds nothing at this scale | PlanSpell's distinctive claim is unsupported. Decide whether a confirm at S scale is still worth it |
| H1 and H2 pass | **The idea works at XS.** Thinking again after a surprise beats both random and expected-uncertainty triggers | Confirm at S scale (section 5), then use the design pilots to tune it |
| H1 fails but H2 passes | Unusual: re-plans help, but the base model is not competitive | Check P5-style splits of compute (`n_t` versus `n_v`) before concluding |

**Also report the zero-plan result.** If zeroing the plan raises BPC by under 0.02, the plan channel is dead. Section 6 then applies before any verdict.

---

## 5. Confirming at S scale (only if H1 passes)

- Runs: B (6 and 8 layers), SB and the best PS variant at S scale (d=256, 60M bytes), 3 seeds each. Add PS-rand if H2 passed at XS.
- The same rules and thresholds apply, with SD re-measured at S.
- This costs about 13 hours, so it runs only if XS passes.

---

## 6. Allowed fallback, declared in advance

If the zero-plan check shows a dead channel in SB or PS:

1. Add the D7 auxiliary loss (predict the next 4 bytes from the plan, at events, annealed to zero by 60% of training) to **every** model, giving plain models the same heads.
2. Rerun the whole table **once**.

No other changes are allowed after results are seen. Anything else is logged as an exploratory deviation.

---

## 7. Cost and order

| Step | Est. time on the M1 |
|---|---|
| Build: minimal model, trigger head, packed event indexing, leak test, FLOP counter, per-byte dump | engineering |
| Learning-rate sweep: 2 families × 3 learning rates, short runs | ~0.5 h |
| B4 ×3, B5 ×3, B6 ×2 | ~1.4 h |
| SB ×3, SB-rand ×3 | ~1.2 h |
| PS, PS-ent, PS-rand × 3 | ~1.8 h |
| Evaluation-only checks | ~0.2 h |
| Diagnostics from [first_test_reasons.md](first_test_reasons.md): probes, counterfactuals, rate sweep, opportunity check | ~0.5 h |
| **Total for the XS verdict** | **~5.5 h** |
| S confirmation, if H1 passes | ~13 h |

The estimates assume about 10 minutes per 4-layer XS run on MPS. They are replaced by measured speed after the first run. If the packed event indexing makes a step more than 1.5× slower than B5, fix the implementation before running the table; slow training would make the comparison impractical, not unfair.

---

## 8. What this test leaves out, on purpose

- **The plan's own surprise.** The trigger uses the trunk's surprise (`c_trunk`), not surprise measured against the plan (σ in the main plan's D4). The plan's own surprise needs readout heads and is tested later if this passes.
- **The trust signal, learned awareness, steering, a plan carried across words, and neuron history.** None of these can rescue a design that fails H1. They are tested only after a pass.
- **Exact sequential re-planning** (re-plans that react to costs under the new plan). The trigger-head design avoids it. If the idea works, the exact version is a refinement.

Before reading H1 or H2, run the checks and the opportunity check in [first_test_reasons.md](first_test_reasons.md), and use its diagnosis guide to explain the verdict.

If the test passes, the design pilots (P1–P4) and the full plan's per-block experiments explain *why* it works and tune it. If it fails, P1 and P2 explain *why not*, at a cost of about 2 hours.

---

## 9. Sessions

Each session answers **one question with a yes or no**. The first two check whether the ideas make sense, using plain transformers only, before any PlanSpell model is built. If an idea fails its check, the session that would build it is skipped.

### Why sessions 1 and 2 come first

Our score on enwik8 is the average number of bits the model pays per byte. To beat a plain transformer **while using the same compute**, PlanSpell cannot just compute more. It has to spend its compute in **better places**: less where extra work does not help, more where it does.

So PlanSpell is really two bets about *where* extra compute pays off:

- **Bet 1:** at the start of words.
- **Bet 2:** right after a letter that surprised the model, in the middle of a word.

If these bets are wrong, no version of PlanSpell can beat the baseline at equal compute, however well we build it. Both bets can be checked with plain transformers alone, before building any of PlanSpell.

**How we see where extra compute pays off.** Train two plain transformers that are the same except for depth: a small one (4 layers) and a bigger one (6 layers). The bigger one does more work at every byte. Then compare what each one pays, byte by byte.

Made-up numbers for the text `the lazy dog`:

| Byte | Small model pays | Bigger model pays | Saved by extra compute |
|---|---|---|---|
| `d` (first letter) | 3.4 bits | 2.6 bits | **0.8** |
| `o` | 0.50 bits | 0.45 bits | 0.05 |
| `g` | 0.30 bits | 0.28 bits | 0.02 |

The last column shows what extra compute was worth at each byte. Across the whole validation text, it shows where extra compute is valuable and where it is wasted.

### Session 1: Is extra compute worth more at word starts? (Bet 1)

**What we run:**
- Plain transformers at 4, 5 and 6 layers. They are needed later anyway, as the baseline that PlanSpell must beat.
- Before training, build:
  - the data split;
  - the plain model;
  - the test that no future text leaks into a prediction.
- Pick the learning rate from 3 short runs.

**What we measure:** add up the savings (4-layer cost minus 6-layer cost) for each kind of byte, and compare two shares:

- the share of all **bytes** that are first letters of words (say 18%);
- the share of all **savings** that falls on first letters.

**How to read it:**

- **First letters get, say, 40% of the savings while being 18% of the bytes:** extra compute is worth about twice as much there as elsewhere. Moving compute to word starts should lower the score at equal compute. Bet 1 makes sense.
- **First letters get about 18% of the savings:** word starts are no more valuable than any other byte. Moving compute there can at best tie a plain transformer. Bet 1 fails.

| First letters' share of savings, divided by their share of bytes | Answer | Next |
|---|---|---|
| 1.5 or more | **Yes** | Go to session 2 |
| 1.2 to 1.5 | **Weak** | Go to session 2; expect only a small Level 1 effect |
| under 1.2 | **No** | Level 1 makes no sense on this data. Skip session 3 |

The same numbers are also split by later letters, spaces and punctuation, markup and digits, to show where else extra compute pays.

**Time:** coding, plus about 1.5 hours of runs.

### Session 2: Does a surprise point to where extra compute pays off? (Bet 2)

**What we run:** nothing new. This is analysis of session 1's saved results only.

**The idea being checked.** When a letter in the middle of a word surprises the model, PlanSpell thinks again (re-plans). The new plan then helps with **the rest of that word**. For that to lower the score, the letters right after a surprise must be places where extra compute saves a lot.

Example: the model expected `dog` but saw `c`. Does the bigger model save a lot on the `at` that follows? If so, a re-plan at `c` could capture that saving.

**What we measure.** Choose 5% of the mid-word bytes in three ways. For each choice, add up the bigger model's savings on the letters that follow, up to the end of the word:

1. **The most surprising bytes** for the small model. This is what PlanSpell would do.
2. **The bytes where the small model was most uncertain beforehand.** This is roughly what BLT, an existing method, does.
3. **Random bytes.** This shows what you get with no plan at all.

**How to read it:**

| Result | Answer | Next |
|---|---|---|
| Surprise beats random by at least 1.5× **and** beats "uncertain beforehand" by at least 10% | **Yes.** Surprise points to where extra compute pays, and better than the existing approach does | Run session 4 later |
| Surprise beats random but not "uncertain beforehand" | **Partly.** Re-thinking helps, but PlanSpell's trigger adds nothing over BLT's | Run session 4 as a test of BLT-style triggers |
| Surprise does not beat random | **No** | Re-planning is not worth building. Skip session 4 |

One more number comes out of this: the **total** savings available after surprising bytes, in bits per byte. That is roughly the most re-planning could ever improve the score. If it is under 0.01 bits per byte, the gain is too small to separate from noise at this scale, so session 4 is skipped.

**Time:** minutes.

**A limit of both sessions:** a bigger model doing extra work at *every* byte is not the same as PlanSpell doing extra work at *some* bytes. These sessions tell us whether each idea makes sense; they do not predict PlanSpell's final score.

**Stop here if both sessions answer No.** Nothing has been spent on building PlanSpell.

### Session 3: Does a model that thinks harder at word starts beat a plain one? (Level 1, only if session 1 is not No)

- **What we run:** build the minimal model. Run SB and SB-rand, 3 seeds each.
- **What we measure:**
  - **H1:** SB against the plain-model curve at equal compute.
  - **H1b:** SB against SB-rand.
  - The diagnostics in [first_test_reasons.md](first_test_reasons.md), including whether the plan is used at all.
- **Time:** coding, plus about 1.5 hours of runs.

### Session 4: Does re-planning after surprise beat the controls? (Level 2, only if session 2 is not No)

- **What we run:** PS, PS-ent and PS-rand, 3 seeds each, sharing seeds.
- **What we measure:** H2 and H2b, and the Level 2 diagnostics.
- **Time:** about 2 hours of runs. It can be split over two sittings, one seed set each.

### Session 5: Verdict and write-up

- Score everything with scripts committed before scoring.
- Give the verdict from section 4.
- Write `results/first_test/RESULTS.md` in four parts:
  1. what we were looking for;
  2. why it might be true;
  3. how we tested it;
  4. the results, in plain language.

### Rules across sessions

- **Before session 3**, write the thresholds and verdict rules into a protocol file and commit it.
- **Every run is reported:** every seed, including failed and restarted runs.
- **The test split is not used.**
- **The larger-scale confirmation** (section 5) is planned only after session 5, and only if Level 1 passes.
