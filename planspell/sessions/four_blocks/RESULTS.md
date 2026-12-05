# Four blocks: the first small run

2026-12-02. One seed, 2.25M training bytes, windows of 64 letters, up to 4 ticks, CPU. Scores are on 16,384 bytes of dev-A. Everything here is exploratory and nothing is tuned. Code as run: `archive/code_four_blocks_first_run/`. Numbers: `results/`.

## What we were looking for
Does the four-block model run as designed, do its blocks do anything, and is the one loss sound?

## Why it might work
The neurons run on from letter to letter, so a direction can follow a string. Every block learns from one loss.

## How
Trained the model, then switched parts off in the trained weights. A plain 4-layer transformer was trained on the same windows for reference (not matched in compute). A second, diagnostic run dropped one term of the loss.

## Results

| | Bits per letter |
|---|---|
| Plain 4-layer transformer, same windows | **2.67** |
| Four blocks, CTM-style loss | 3.57 |
| Four blocks, loss on the emitted answer only (diagnostic) | 3.34 |

**Both four-block runs are much worse than the plain model.**

### The loss has a flaw (the main finding)
Half the loss is the cheapest tick, which is only known afterwards. The ticks learned to bet on different letters.

| | CTM-style | Answer only |
|---|---|---|
| Ticks disagree on their top letter | **97%** | 35% |
| Best tick with hindsight | 2.24 bits | 3.09 |
| Emitted answer | 3.57 | 3.34 |
| Each tick alone | 3.9 to 5.3 | 3.5 to 3.6 |

A low "best tick" cost can't be collected, because which tick is best is unknown when the letter is emitted. In a classification task with one fixed answer, this matters less.

### What worked
- The loop runs with no leaks; the tests pass, and no value became infinite.
- **Memory is used:** starting the mind afresh at every letter costs 0.90 bits (CTM-style) and 0.75 (answer only).
- **Awareness is used:** with both its push and its change off, 0.26 and 0.30 bits. The push matters more than the change (0.26 against 0.09).
- **Confidence means something:** the most confident tenth of letters cost 0.78 and 0.72 bits, the least confident 5.2 and 4.9.

Switching parts off in trained weights overstates their value, because the rest was trained with them.

### What did not work
- **Varying ticks:** letters take 3.9 to 4.0 of 4 ticks, because confidence rarely passes 0.9. Lowering the line costs bits: answer-only 3.50 at 3.75 ticks, 4.03 at 2.5, 4.37 at 1.
- **Reading the text:** the first tick of the CTM-style model (4.97 bits) is about as bad as ignoring the text.
- **Slow start:** about 150 steps near the cost of letter frequencies. The plain model learns faster per byte.

## What we do not know
- Whether it catches up with more training. 2.25M bytes is tiny, and the plain model is ahead partly because it learns faster at this size.
- **A possible reason (untested):** intuition sees the text only through one attention read per tick. It never sees the letter's own state directly, which the plain model does. That may be the bottleneck.

---

# Second set: memory off, awareness picks outright or blends

2026-12-02. Same data, steps, size and loss. Two seeds each. Code as run: `archive/code_four_blocks_second_run/`. Numbers: `results/compare_runs.json`.

## What we were looking for
Does a true choice by awareness (look *or* think) help, and how much does memory across letters matter?

## Why it might be true
A choice gives each action full strength. And attention can read the whole text again, so it might replace the carried neurons.

## How
Memory off means the neurons start afresh at every letter. They still carry on over that letter's own ticks. The blend runs separate the two changes.

## Results

| Bits per letter (dev-A) | Seed 0 | Seed 1 | Mean |
|---|---|---|---|
| Plain 4-layer | 2.67 | 2.66 | **2.66** |
| Memory on, blend (first run, one seed) | 3.57 | – | 3.57 |
| Memory off, **pick** | 4.04 | 3.90 | **3.97** |
| Memory off, **blend** | 3.87 | 4.15 | **4.01** |

- **Picking did not help:** the 0.04 difference is far inside the seed spread (0.14 and 0.27).
- **Switching memory off costs about 0.4 bits,** and every memory-off run is worse than the memory-on run. Only one memory-on seed exists, so this is suggestive.
- **Fewer ticks did not follow.** Every run uses all 4 ticks. With only 1 tick allowed, the runs pay 5.3 to 8.9 bits.
- **The ticks still gamble, and more:** they disagree on their top letter 100% of the time in all four runs. Some ticks cost 8.2 to 9.0 bits, worse than blind guessing (8 bits), while the best tick with hindsight looks good (2.6 to 2.7). This is the same symptom in all five runs with this loss.
- **Choices look like habits, not decisions:** in pick, seed 0 chose thinking at tick 1 for essentially every letter and seed 1 for almost none. I did not measure how much the choice varies from letter to letter within a tick.

## What it means
The four memory-off runs and the first run share one pattern, whatever awareness or memory does: the loss lets the ticks split the work of guessing. That points at the loss ahead of awareness.

---

# Third: answer-only loss, memory off, true choice

2026-12-02. One run, seed 0, same data and steps as the others.

| Bits per letter (dev-A) | Score |
|---|---|
| Plain 4-layer, seed 0 | 2.67 |
| Memory on, blend, answer only | 3.34 |
| **Memory off, pick, answer only** | **3.60** |
| Memory off, pick, CTM loss (seeds 0, 1) | 4.04, 3.90 |

- **The gamble is gone.** Ticks disagree on their top letter 26% of the time (100% with the CTM loss).
- **Thinking adds almost nothing.** The first tick alone scores 3.67 and all four give 3.60. Later ticks on their own are worse (3.77, 3.95, 4.10).
- **Awareness adds almost nothing:** removing its push and change costs 0.07 bits. It picks thinking 86 to 88% of the time, at every tick.
- **The base is weak:** at one tick the model is 3 context layers, one attention read and two small networks, yet it is 1.0 bit worse than the plain 4-layer model on the same text.

---

# Fourth: looking inside the third run

2026-12-02. EXPLORATORY, no new model trained except the plain reference, retrained to keep its inside (it gave its recorded 2.67 again). Numbers: `results/trace_run.json`, `results/trace_context.json`. Page: `docs/what_fails.html`.

## What we were looking for
Which block fails first.

## How
Swapped inputs, forced choices, replaced far text with other text, and fitted small linear read-outs at each stage. Text further than k letters back was replaced with unrelated text.

## Results
- **The model is close to pair counting:** 3.60 against 3.68 for counting which letter follows which. Plain: 2.67.
- **It barely uses the text:** from 2 to 63 real letters the cost falls 0.34 bits; the plain model's falls 1.48.
- **The loss is already in the three context layers:** read-out 3.82 after them, 2.79 for the plain model after its first three.
- **Attention** puts 44% of its weight on the letter's own place; the query change is about 2.5% of the query and moves 2-3% of the weight.
- **Awareness:** always think 3.64, always look 3.62, its own choice 3.60, better of both with hindsight 3.57.
- **Reason is used:** swapping synchrony between letters costs 0.46 bits, swapping attention 2.18.

## What it means
The earlier guess (intuition never sees the letter's own state) is not supported: attention already reads that place, and the state there is poor. Why the layers failed is not known: a weak learning signal or the missing start-size scaling of the layers are untested guesses.

---

# Fifth: the focus model, habits first, overnight

2026-12-03. Three runs of 10,000 steps, seed 0, the same bytes as the plain run. Scores are on 16,384 bytes of dev-A. Code as run: `archive/code_focus_first_run/` (fingerprints unchanged). Numbers: `runs/H_*/log.jsonl`, `results/habit_first_console.log`.

## Correction to the fourth section
I wrote that the missing own state was not supported as a cause. A trial (`results/habit_trial.json`, intuition alone, 1,100 steps, plain 2.67) says otherwise: as before 3.49, small start 3.58, **attention's own query added to what it found 2.89**, both 2.81. Attention putting 44% of its weight on the letter's place did not make that state easy to reach. One seed.

## What we were looking for
1. Can intuition alone read nearly as well as a plain transformer?
2. Does reasoning on top help?
3. Does learning habits first help?
4. Does memory across letters help?

## Why it might work
Habits first gives reasoning a good base. Reason starts unheard, so adding it disturbs nothing.

## How
- **H_cycles** (memory on): habits to step 4,000, thinking to 5,500, habits to 6,500, thinking to 7,750, habits to 8,750, thinking to 10,000.
- **H_memory_off, H_memory_on:** the same model, thinking from the start.
- Limits were set in the header of `habit_first_runs.py` before running.

## Results

| Bits per letter (dev-A) | Step 1,000 | 4,000 | 7,000 | 10,000 | Time |
|---|---|---|---|---|---|
| Plain | 2.723 | 2.181 | 2.018 | **1.939** | 13 min |
| H_cycles | 2.833 | 2.265 | 2.088 | **2.011** | 114 min |
| H_memory_off | 2.793 | 2.274 | 2.104 | **2.025** | 59 min |
| H_memory_on | 2.559 | 2.254 | 2.135 | **2.067** | 261 min |

| Limit | Result |
|---|---|
| 1. Habits within 0.20 of plain at step 4,000 | **Pass:** 0.084 behind |
| 2. Final answer 0.05 below the best habit score | **Fail:** 2.011 against 2.017, 0.006 |
| 3. Cycles 0.1 below memory-on | **Fail:** 0.056 |
| 4. Memory-on 0.1 below memory-off | **Fail:** 0.043 the other way |

| At step 10,000 | First tick | Answer | Best tick, hindsight | Ticks |
|---|---|---|---|---|
| H_cycles | 2.015 | 2.011 | 1.977 | 3.21 |
| H_memory_off | 2.070 | 2.025 | 1.921 | 3.26 |
| H_memory_on | 2.324 | 2.067 | 1.869 | 3.40 |

- **The shortcut fixed most of the reading fault.** The gap to plain went from about 1 bit to 0.07-0.13.
- **No sudden jump.** Between steps 4,000 and 10,000 the gap to plain is nearly flat for H_cycles (0.084 to 0.072) and H_memory_off (0.093 to 0.086), and grows for H_memory_on (0.073 to 0.129).
- **Memory-on learns fastest at first:** 0.16 ahead of plain at step 1,000, level around 3,000, then behind.
- **In H_cycles later ticks add 0.004 bits.** Reason's gradient is 0.05 against 0.74 for attention. In the memory-on run the answer is 0.26 below the first tick, but every later tick alone is worse than the first (2.32, 2.39, 2.38, 2.50): the gain comes from picking the most confident guess (see the sixth section).
- **Ticks stay at 3.2 to 3.4 of 4** because confidence passes 0.9 only for some letters.
- **The hindsight best tick is not a reachable score:** it picks using the true letter. It shows the ticks differ, not that awareness could choose well.

## What we do not know
- One seed per run; earlier seed spreads were up to 0.14 to 0.27, so the order of the three H runs is not established. Dev-A is only 16,384 bytes.
- Whether fewer or no habit phases would serve H_cycles as well: it is not separated from the shortcut, and total training differs in how many steps reason got (4,000).
- The model is not matched to plain in compute, and its weight file is larger (8.8 MB against 7.4 MB).
- Why memory-on fades after a fast start, and whether reason could be made to matter: untested.

---

# Sixth: why reasoning did not learn

2026-12-03. EXPLORATORY, evaluation only (small read-outs were fitted). Code: `focus_parts.py`, `focus_trace.py`. Numbers: `results/focus_trace.json`. Page: `docs/why_reason.html`.

## What we were looking for
Is reason unable to learn, unheard, or useless?

## How
Compared the learning signals in the logs, cut or swapped what intuition hears, measured what changes between ticks, fitted read-outs on what attention and reason know, and split the bits by kind of letter.

## Results

| | Habits first | Memory off | Memory on |
|---|---|---|---|
| Loudness of reason next to attention, in intuition | 3% | 73% | 99% |
| Average learning signal, reason / attention | 0.04 | 0.40 | 1.65 |
| Bits added by silencing reason | 0.007 | 0.97 | 2.04 |
| Bits added by another text's reason | 0.010 | 1.89 | 2.69 |
| Attention result changed between tick 1 and 4 | 0.9% | 2.1% | 25% |
| Read-out: attention / reason / both | 2.18 / 2.77 / 2.19 | 2.48 / 2.51 / 2.32 | 2.89 / 2.56 / 2.43 |
| Resetting the mind each letter | 0.016 | – | 1.64 |

- **Habits first starves reason.** Its signal is about 1/25 of attention's, intuition hears it at 3%, and it knows nothing that attention doesn't.
- **Thinking first makes reason needed but not better.** It is heard, and cutting it hurts a lot, but attention then reads less (read-out 2.48 and 2.89 against 2.18) and the total ends worse.
- **Later ticks do not refine.** In every run a single later tick is about as good as or worse than tick 1.
- **Word starts cost about 4.2 bits in every model, plain included (4.14),** and thinking saves 0.01 there in the habits-first run.

## What we do not know
- The order of causes is my reading. The read-outs show reason holds nothing extra now; they do not show it could not.
- Cutting a part of a trained model overstates its value, since the rest relies on it.
- One seed each.
