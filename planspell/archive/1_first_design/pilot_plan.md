# PlanSpell: pilot experiments for design

> **Superseded (2026-12-02):** replaced by the sessions in [SESSIONS.md](../../docs/SESSIONS.md).

The experiment plan in [analysis_and_experiments.md](analysis_and_experiments.md) **tests** a model that has already been designed. This pilot comes before it. Its job is to **choose the design**: which parts are worth building, where the extra compute should go, what should trigger a re-plan, and how big each part should be.

> **Status:** a plan. Nothing has been run. Runs **after** [first_test.md](first_test.md): to tune the design if that test passes, or to explain the failure if not. Every pilot result is **exploratory**. It informs the design and the thresholds that get frozen; it is never reported as evidence that PlanSpell works.

---

## Contents

1. [The idea behind this pilot](#1-the-idea-behind-this-pilot)
2. [Design questions](#2-design-questions)
3. [Shared setup](#3-shared-setup)
4. [P0. Instruments](#p0-instruments)
5. [P1. Depth sweep and the routing curves](#p1-depth-sweep-and-the-routing-curves)
6. [P2. Bit budget per block](#p2-bit-budget-per-block)
7. [P3. How good can a plan be?](#p3-how-good-can-a-plan-be)
8. [P4. A planted plan: what to do when the plan is wrong](#p4-a-planted-plan-what-to-do-when-the-plan-is-wrong)
9. [P5. Minimal build: how to split compute](#p5-minimal-build-how-to-split-compute)
10. [From results to design: the decision table](#10-from-results-to-design-the-decision-table)
11. [Cost and order](#11-cost-and-order)

---

## 1. The idea behind this pilot

Most design questions about PlanSpell can be answered **before PlanSpell exists**, with plain transformers and cheap analysis, because they are really questions about the data and about where extra computation pays off:

- **Extra depth everywhere, read selectively.** Train plain models of several depths. The bytes where a deeper model beats a shallower one are where extra compute is worth spending. Any rule for when to think (a boundary, a surprise, high uncertainty) can then be scored by how much of that gain it would capture if it switched on the deeper model only where it fires. This scores the awareness design without training any awareness.
- **Upper bounds first.** For each block, measure the most bits it could possibly address. A block whose upper bound is tiny is not worth building, however clever it is.
- **Planted plans.** Give a model a plan of *known* accuracy (sometimes right, sometimes deliberately wrong) to learn how a spelling head should treat a plan that turns out to be wrong. This is a probe with leaked information; its BPC is never reported.
- **A minimal build last.** Only then build the smallest working version, to settle how to split compute between the every-byte trunk and the boundary-only plan.

Each pilot ends in a **decision rule** written now: *if the result is X, the design does A; otherwise B*. Section 10 collects them.

---

## 2. Design questions

| # | Question | Pilot |
|---|---|---|
| Q1 | Is spending extra compute at word boundaries worth building at all? | P1, P5 |
| Q2 | Which bytes should start a plan: SpaceByte's rule, every space-like byte, and should markup get plans? | P1, P2 |
| Q3 | What should trigger a mid-word re-plan: the surprise just felt, the uncertainty predicted, or a learned mix? | P1 |
| Q4 | Is there enough left to gain mid-word to justify re-planning at all? | P2 |
| Q5 | Does a plan need to last the whole word, or does extra thinking only help the next byte? | P1 |
| Q6 | Does more depth produce better plans, and so is a bigger verbal tick worth it? | P3 |
| Q7 | How should a wrong plan be handled: trust features, re-planning, or neither? | P4 |
| Q8 | How should compute be split between the trunk and the plan, and what should the plan read? | P5 |
| Q9 | Should attention steering (copying from earlier text) be a priority? | P2 |

Not covered by the pilot: whether a plan carried across words helps (it needs a long-context build) and neuron history. Both stay in the main plan's E12.

---

## 3. Shared setup

- **Scale:** XS (d=192, ctx 512, 20M training bytes), as in the main plan. One check at S scale in P1.
- **Two halves of validation, so the design is not tuned to the numbers it is judged on:**
  - **dev-A** = the first 2.5M validation bytes. Used to fit thresholds and the learned trigger, and to choose.
  - **dev-B** = the last 2.5M bytes. Every pilot number reported comes from here.
  - The **test split is not touched.**
- **Seeds:** 2 per configuration, except where stated. Both seeds are reported.
- **Notation:**
  - `c_m(t)` is model m's cost for byte t, in bits.
  - `H_m(t)` is the entropy of model m's prediction for byte t+1, made after reading byte t.
  - **Headroom** `h(t) = c_shallow(t) − c_deep(t)` is how many bits a deeper model saves on byte t.

---

## P0. Instruments

These are the same as E0 in the main plan, and P1–P5 depend on them:

- the leak test;
- the byte-class tagger (`markup`, `word-1`, `word-2`, `word-3+`, `space-like`, `digit`, `non-ASCII`);
- the repeat flag;
- the FLOP counter;
- a dump writer that saves `c(t)` and `H(t)` as float16 for every validation byte, for every model.

**Also measure** real seconds per training step at XS. The pilot's time estimates are replaced by this number before anything else is run.

---

## P1. Depth sweep and the routing curves

**Answers Q1, Q3, Q5, and part of Q2.**

### What to run

- Plain nanoGPT at XS with **2, 3, 4, 6 and 8 layers**, 2 seeds each.
- One extra pair at S scale (6 and 12 layers, 1 seed) to check that the pattern holds at a larger size.
- Dump `c(t)` and `H(t)` for every model on all of validation.

The main pair for headroom is **4 layers (shallow) against 8 layers (deep)**. The other depths show whether the pattern is stable or changes with depth.

### What to compute

**1. Headroom map.** The mean `h(t)` per byte class and per position within the word (k = 1, 2, 3, …). Report each class's share of the bytes, of the bits, and of the headroom. Also report how the headroom per class grows from 2 to 8 layers: a class that keeps gaining is short of depth.

**2. Routing curves.** A *trigger* is any rule, computed from the shallow model at byte t (so it is causal), that decides where extra compute is spent. For each trigger and each firing rate ρ:

> **Captured(ρ)** = the share of all headroom that lies on the bytes the trigger serves.

A trigger that fires at a rate ρ at random captures about ρ, so **lift = Captured / ρ** shows how much better than random a trigger is.

The triggers to score:

| Trigger | Fires at byte t when … | Stands for |
|---|---|---|
| T-event | t is a D1 plan event (SpaceByte rule) | Stage A boundaries |
| T-event-all | t is any space-like byte | variant D1b |
| T-surprise | `c_shallow(t)` is above a threshold | PlanSpell re-plan |
| T-entropy | `H_shallow(t)` is above a threshold | BLT-style |
| T-learned | a logistic regression on causal features is above a threshold | a learned awareness policy |
| T-random | random | control |
| T-oracle | `h` on the served bytes is among the largest | upper bound for any trigger; uses the answer |

- **T-learned features:** `c(t)`, `H(t)`, `H(t−1)`, `k`, the byte class of t, and whether t is space-like. Fit on dev-A, with the target being the headroom on the served bytes.
- **Thresholds** are set on dev-A to hit each ρ.

Each trigger is scored two ways:

- **Next byte only:** extra compute at t serves only byte t+1.
- **Rest of the word:** a trigger at t serves bytes t+1 up to the next plan event. This is what a lasting plan would do.

Each is scored on two populations:

- **All bytes**, at ρ = 10%, 20% and 30%, for choosing where plans start.
- **Mid-word bytes only** (word-2 and later), at ρ = 2%, 5% and 10% of all bytes, for choosing what triggers a re-plan.

### What it tells the design

| Result | Design choice |
|---|---|
| T-event lift at its own rate is at least 1.5 (provisional) | Boundary plans are worth building (Q1: yes) |
| T-event lift is below 1.2 | Boundaries are not special: skip Stage A's boundary story. If anything is built, it is a learned or entropy trigger (BLT/H-Net direction) |
| T-event-all beats T-event by more than 10% relative captured headroom at matched rate | Use D1b events |
| On mid-word bytes, T-surprise beats T-entropy by more than 10% relative | Keep **realized surprise** as the re-plan trigger: the PlanSpell idea has support |
| T-entropy beats T-surprise | Use predicted entropy instead; the re-plan idea reduces to BLT |
| T-learned beats the best single trigger by more than 10% relative | A learned awareness policy (Stage C) is worth building; use T-learned's largest weights as the policy's inputs |
| T-learned is within 10% of the best single trigger | Skip Stage C and use the single rule |
| The "rest of the word" score is clearly above the "next byte" score | Plans should persist until the next event (as designed) |
| The two scores are about equal | Extra compute only helps the next byte. A lasting plan has no value beyond extra depth; build SpaceByte-style blocks rather than a plan slot |
| The best trigger captures less than half of what T-oracle captures | There is room for a better trigger; note it for the main plan |

**Caveat:** this assumes extra compute at some bytes can reproduce what a deeper model computes everywhere. It cannot fully: the deeper model's lower layers are deeper at every byte. Routing curves rank the triggers; they do not predict BPC.

---

## P2. Bit budget per block

**Answers Q2, Q4 and Q9. No training: analysis of the P1 dumps only.**

Each block can at best fix the bits that fall where it acts. This pilot measures those bits, and the headroom on them, for each block.

| Block | Bits it could address | Measured as |
|---|---|---|
| Plan at boundary | Bytes in words that follow a plan event | bits and headroom on word-1, word-2, word-3+ |
| Re-plan | Bytes left in a word after a mid-word surprise | for surprise thresholds θ = 3, 5 and 7 bits: total bits and headroom on the bytes after the surprise, up to the word's end, divided by the number of bytes in the text (in BPC) |
| Steering and copying | Words that already appeared in the previous 512 bytes | bits and headroom on the repeat subset |
| Plans inside markup | Bytes inside markup | bits and headroom on markup, and the share of plan events that fall in markup |

Also report:

- how often a mid-word surprise happens, per 1,000 bytes;
- the bits remaining in a word after its first k bytes, for k = 1, 2, 3. This shows how quickly a word becomes predictable.

### What it tells the design

| Result | Design choice |
|---|---|
| Headroom after mid-word surprises is under 0.01 BPC at θ = 5 | Re-planning cannot pay off at this scale. Drop Stage B and the trigger experiments (E9, E10) from the main plan |
| Headroom on the repeat subset is under 10% of all headroom | Steering is low priority; drop E11 |
| Markup holds more than 25% of plan events but under 10% of the headroom | Suppress plan events inside markup (a new D1 variant) |
| After the first byte, the rest of the word costs under 0.3 bits per byte in the deep model | Interiors leave nothing to gain; the plan matters only for the first one or two bytes. The readout heads (D4) can stop at k = 2 |

---

## P3. How good can a plan be?

**Answers Q6.**

A plan is only as useful as its guess of the next word.

**The model's probability on the true word.** This comes straight from the dumps:

- it is `2^(−sum of c(t) over the bytes of the word, up to and including the space-like byte that ends it)`;
- report its distribution per depth (2 to 8 layers), split into prose, markup and repeat words;
- this is the "plan quality" each depth could reach.

**Top-1 and top-5 word accuracy:**

- on 5,000 plan events sampled from dev-B;
- use beam search over bytes (beam 8, at most 20 bytes, stopping at a space-like byte);
- for the 4- and 8-layer models.

### What it tells the design

| Result | Design choice |
|---|---|
| Top-1 word accuracy rises by at least 5 points from 4 to 8 layers | Depth makes better plans: give the verbal tick real depth (more event layers in P5) |
| Accuracy hardly changes with depth | Plans are limited by information, not depth. Keep the verbal tick small and look for gains from copying or longer context instead |
| Top-1 word accuracy is under 30% at 8 layers | A plan is mostly wrong. Wrong-plan handling (P4) and re-planning become central, and P4's results decide whether the design can work |

The top-1 accuracy also sets which planted-plan accuracy in P4 is the realistic one.

---

## P4. A planted plan: what to do when the plan is wrong

**Answers Q7.**

### The probe

- A 4-layer XS model is given a plan at each plan event: a small encoding of a **plan word**, read before the last layer and kept until the next event. The encoding is the first 8 bytes of the plan word, each byte embedded with its position, summed.
- The plan word is the **true next word** with probability `a`, and a **wrong word** otherwise.
- The model knows neither `a` nor whether the plan is right.

Wrong words come in two kinds, half and half:

- **Easy wrong:** a random frequent word. It usually disagrees at the first byte.
- **Hard wrong:** a word that shares the first 1–2 bytes with the true word. It disagrees later, which is the dangerous case.

### Configurations (1 seed each; the effects should be large)

| Config | a | Trust features |
|---|---|---|
| P4-a50 | 0.5 | off |
| P4-a50-T | 0.5 | on |
| P4-a80 | 0.8 | off |
| P4-a80-T | 0.8 | on |
| P4-mix | drawn per window, uniform 0.2–0.9 | off |
| P4-mix-T | drawn per window, uniform 0.2–0.9 | on |

- **Trust features** are D5 from the main plan, computed exactly: `k`, and whether the bytes so far agree with the plan word.
- **Control:** the plain 4-layer model from P1.

### What to measure (on dev-B, with the same planted plans for every model)

- **Damage of a wrong plan:** the extra bits a model pays, against the control, on words with a wrong plan:
  - at the first byte;
  - at the byte where the plan is first contradicted;
  - on each byte **after** that point.
- **Recovery:** how many bytes after the contradiction it takes for the extra cost to fall below 0.1 bits per byte.
- **Value of a right plan:** the bits saved on words with a right plan, per byte class.
- **Gain against accuracy:** BPC against `a` (using the P4-mix model at a range of `a`). Read it off at the realistic accuracy from P3.

This BPC uses leaked information. It is a design probe only and is never compared with real models.

### What it tells the design

| Result | Design choice |
|---|---|
| Without trust features, the extra cost after a contradiction falls below 0.1 bits within one byte | The spelling head already ignores a broken plan. Drop the trust features. A re-plan's value is only in *finding the new word*, so the re-plan should read the contradicting byte and need not take the old plan as input |
| The extra cost lasts several bytes without trust and disappears with trust | Keep the trust features (D5), especially the agreement term `Λ` |
| The extra cost lasts several bytes even with trust | A wrong plan is sticky. Re-planning is needed to *stop damage*, so trigger it on the plan's own surprise, `σ` |
| Hard-wrong words cost much more than easy-wrong ones | Re-plans should be allowed at any byte of a word, not just at the first contradicting byte after a boundary |
| The gain read off at the realistic accuracy is under 0.02 BPC | Even a perfect plan channel adds little at the accuracy a real model can reach. The plan story would be no more than SpaceByte-style extra compute. Decide whether to continue before P5 |

---

## P5. Minimal build: how to split compute

**Answers Q1 directly, and Q8.**

### The minimal model

- `n_t` trunk layers run at every byte.
- An **event stack** of `n_v` layers runs only at plan events.
- Its output at the last event before byte t is added to byte t's state before the trunk's last layer. That last layer acts as the intuition tick.
- Compute per byte is about `n_t + r·n_v` layers, where r ≈ 0.2 is the event rate measured in P1.
- The configurations below hold this near the 4-layer baseline.

### Configurations (XS, 2 seeds)

| Config | `n_t` | `n_v` | Events at | Event stack reads |
|---|---|---|---|---|
| B (reused from P1) | 4 | 0 | n/a | n/a |
| A1 | 3 | 5 | D1 events | earlier event states only (SpaceByte-style) |
| A2 | 2 | 10 | D1 events | earlier event states only |
| A1-rand | 3 | 5 | random, same rate | earlier event states only |
| A1-bytes | 3 | 5 | D1 events | first layer attends over all byte states (PlanSpell-style), the rest over event states |

Also run, at evaluation only:

- **zero-plan:** replace the event stack's output with zeros in A1 and A1-bytes. This checks that the channel is used.
- **measured speed:** real time per step against B. Gathering and scattering event positions on MPS can be slow, and this shows whether the design is practical on this machine.

### What it tells the design

| Result | Design choice |
|---|---|
| A1 or A2 beats B by the screening margin (0.005 BPC) and beats A1-rand | Boundary compute works at this scale. Proceed to the main plan's E3 with the better split |
| A2 beats A1 | Move more depth to the events. Try `n_v` = 15 in the main plan |
| A1 beats A2 | The trunk needs its depth. Keep `n_t` near the baseline's depth and keep the event stack small |
| A1-rand is about as good as A1 | The gain is just extra depth. Boundaries do not matter (this should agree with P1's T-event lift) |
| A1-bytes beats A1 | The plan should read byte-level states (the PlanSpell form, D3). Otherwise use the cheaper SpaceByte form |
| Zeroing the plan barely changes BPC (under 0.02) | Dead channel. Make the auxiliary loss (D7) required, not optional |
| The step time of A1 is over 1.5× B's | Event gathering is too slow on MPS. Simplify the implementation before any larger runs, or rent a GPU |
| None of A1/A2/A1-bytes beats B | Stop. Report the pilot. Before going further, decide whether the idea is worth testing on a GPU at a larger scale |

---

## 10. From results to design: the decision table

This maps each part of the v1 specification (section 2 of the analysis) to the pilot that decides it and to the default if the pilot is inconclusive.

| Spec item | What is decided | Pilot | Default if inconclusive |
|---|---|---|---|
| Go / no-go | Build PlanSpell at all? | P1 (T-event lift), P5 | Go only if both P1 and P5 pass |
| D1 events | SpaceByte rule, every space-like byte, or no events inside markup | P1, P2 | SpaceByte rule |
| D3 verbal tick | Depth of the event stack; reads byte states or event states | P3, P5 | Event states (cheaper) |
| D4 readout | How many bytes ahead the readout heads predict | P2 | 4 |
| D5 trust | Keep or drop the trust features | P4 | Keep (cheap) |
| D6 intuition | Plan lasts the whole word or only the next byte | P1 | Whole word |
| D7 auxiliary loss | Optional or required | P5 | Annealed, as specified |
| D8 re-plan | Build Stage B at all; which trigger; whether to take the old plan as input | P1, P2, P4 | Realized-surprise trigger, no old plan |
| D9 awareness | Build Stage C or use a fixed rule | P1 (T-learned) | Fixed rule |
| E11 steering | Keep or drop | P2 | Drop |

After the pilot:

1. Update the v1 specification with these choices.
2. Rewrite the main plan's cut list.
3. Then freeze the protocol.

**Confirmatory runs use new seeds.** Pilot runs never count toward a confirmatory result.

---

## 11. Cost and order

These are estimates (about 10 minutes per 4-layer XS run, scaled by depth). P0 replaces them with measured times.

| Step | Runs | Est. time |
|---|---|---|
| P0: instruments, leak test, speed measurement | n/a | engineering, about 15 min of compute |
| P1: XS depths 2, 3, 4, 6 and 8 × 2 seeds | 10 XS | ~2 h |
| P1: S check, 6 and 12 layers × 1 seed | 2 S | ~3.3 h (optional; run last or overnight) |
| P2: analysis of the dumps | none | minutes |
| P3: beam search on 5,000 events × 2 models | evaluation only | ~0.5 h |
| P4: 6 planted-plan configurations × 1 seed | 6 XS | ~1.2 h |
| P5: 4 new configurations × 2 seeds | 8 XS | ~1.5 h |
| **Total** | | **~5 h, plus 3.3 h for the optional S check** |

### Order

```
P0 ─► P1 (XS) ─► P2, P3 (analysis only)
                   │
         gate: is the T-event lift below 1.2 AND T-entropy/T-learned also flat?
                   ├─ yes ─► stop: extra compute has no good place to go at this scale
                   │
                   ▼
                  P4 ─► P5 ─► decision table (section 10) ─► update spec ─► freeze protocol
                                                                   (P1 S check whenever the Mac is free)
```

P4 and P5 can be run in either order. P4 runs first because its result can stop the plan story early (the gain at realistic accuracy), and it is cheaper.
