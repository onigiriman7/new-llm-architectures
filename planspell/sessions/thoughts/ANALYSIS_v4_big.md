# Version 4, the long run: analysis

2026-12-04. One run, seed 0, 24,000 steps (6.8 hours on the M1). Run name `T_thoughts_four_big`.
All scores are on dev text. The enwik8 test split was not touched.

## The short answer

- **Best version so far, and stable.** Dev bits fell to **1.918**. The first version 4 reached 2.262 and version 3 reached 2.157. The memory now helps steadily over 4,096 letters instead of falling apart.
- **Close to the plain transformer, but not ahead of it.** A plain 4-layer transformer of about the same size, trained 13 minutes, scores 0.02–0.06 bits better. Version 4 took 2.4× as many steps and about 30× the time.
- **3 of 7 behaviour tests passed** (the first version 4 passed 2):
  - Passed: the memory matters, it holds across blocks, and it looks more when unsure.
  - Failed: the feeling, looks that build on each other, D reacting to surprise, and boredom.
- **PID was worth it.** Taking away P costs the answer 0.44 bits, D costs 0.30, and I costs 0.11. Without P and D, the feeling falls apart.
- **The first version 4 failed because of a trance, not memory drift.** I gave you the wrong cause earlier. Making every letter look at least once fixed it.

---

## 1. What we were looking for

Whether one memory, read three ways, can carry a model through text:
- **P:** now, the last couple of letters.
- **I:** what has built up over about 64 letters.
- **D:** how much things just changed.

We wanted to see three things:
1. A **feeling** for the next letter before looking at the text.
2. **Looks** that each fetch something new.
3. **Stopping** once the model is sure.

We also asked how close a longer run gets to the benchmark.

## 2. Why it seemed plausible

The first version 4 (8,000 steps) showed early signs, such as more looks on word starts. It broke on longer texts, though. With a fix for that and three times the training, the memory could have time to become useful.

## 3. How

- **Model:** the same as the first version 4.
  - One memory of 96 neurons. Their pairs are read as P, I and D, 32 each.
  - Tick 0 is the **feeling**: a guess from memory alone, without seeing the text.
  - Then come up to 3 **looks** at the text. Each look is asked for by the memory, moves the memory, and gives a new guess.
  - Looking stops once confidence reaches 0.9.
- **Loss:** the same as before. It is the average over ticks of the bits of the standing guess, plus 0.1 × unsureness.
- **Two fixes** (code as run: `archive/code_thoughts_four_big/`):
  1. **Every letter looks at least once** (`least_looks=1`). This fixes the trance (section 4).
  2. **Each training stream gets a fresh memory every 1,024 letters,** two streams at a time.
- **Training schedule:**

  | Phase | Steps | What learns |
  |---|---|---|
  | Habit | 0 – 3,000 | intuition alone |
  | Frozen | 3,000 – 6,000 | only the memory side |
  | Together | 6,000 – 24,000 | everything |

  - Batch 32 × 64 letters, so about 49M bytes seen in all, roughly half of the training text once.
- **Behaviour tests:** the same seven tests and limits, set before the first version 4 was trained (`behaviours_four.py`).
- **Midpoint check (step 13,500):**
  - No broken numbers in the weights.
  - On 32 texts of 1,000 letters, bits were flat across the text (2.20 → 2.15).
  - Every text gained from the memory (0.47 to 1.23 bits).
  - So I let the run finish unchanged.

## 4. The trance: a correction

In `RESULTS.md` §5 I blamed the first version 4's failure on memory that slowly drifts. That was wrong.

**What really happened:**
1. Some letters got a confident feeling, so the model skipped every look.
2. The memory only moves when the model looks, so it froze.
3. A frozen memory gives the same confident feeling on the next letter. So the model never looked again, and the text was stuck for good.

In the worst text, from letter 192 on there were no looks, about 8 bits per letter, and D sat at a constant 1.01. Only 5 of 32 texts fell into this. The other 27 gained about 0.2 bits per letter, steadily, the whole way. The trance texts dragged the average down until it looked like slow drift.

**Fix:** every letter now looks at least once, so the memory can't freeze. The stream resets were kept too, but the long-text test below shows they hardly matter now.

## 5. Results

### 5.1 Training

| Step | Phase | Dev bits | Feeling bits | Intuition alone | Looks per letter |
|---|---|---|---|---|---|
| 3,000 | habit | 2.369 | (not trained) | 2.369 | 2.66 |
| 6,000 | frozen | 2.260 | 3.494 | 2.369 | 2.55 |
| 9,000 | together | 2.180 | 3.274 | 2.583 | 2.47 |
| 12,000 | together | 2.091 | 3.172 | 2.651 | 2.42 |
| 15,000 | together | 2.008 | 3.065 | 2.706 | 2.40 |
| 18,000 | together | 1.975 | 3.039 | 2.750 | 2.37 |
| 21,000 | together | 1.902 | 2.966 | 2.709 | 2.36 |
| 24,000 | together | **1.918** | 2.975 | 2.791 | 2.36 |

- Dev bits kept falling until about step 21,000, then levelled off as the learning rate reached its floor.
- **Intuition alone gets worse** once everything trains together (2.37 → 2.79). Intuition learned to lean on the memory's voice, so without it, it is worse than it was after the habit phase. That matters for the first behaviour test below.

### 5.2 How close to the benchmark

**A fair comparison, same text, similar size:**

| Model | Weights | Training | Plain's dev windows (64 letters, fresh) | Version 4's dev texts (256 letters) |
|---|---|---|---|---|
| Plain 4-layer transformer (`L_plain`) | 1.84M | 10,000 steps, 13 min | **1.939** | **1.901** |
| Version 4, long run | 2.06M | 24,000 steps, 6.8 h | 1.997 | 1.918 |

On its own dev texts, the plain model reads each 64-letter window fresh.

- **Version 4 is 0.02–0.06 bits behind,** after 2.4× the steps.
- **Per step it is about 13× slower:** every letter runs a feeling and about 2.4 looks one after another.
- The plain model was trained only to 10,000 steps. With 24,000 it would very likely pull further ahead.

**Published enwik8 numbers (test split, for scale only):**

| Model | Bits per letter |
|---|---|
| LSTM (Graves, 2013) | 1.67 |
| 12-layer transformer (Al-Rfou et al., 2018; 44M weights) | 1.11 |
| Transformer-XL (large) | 0.99 |

- Those models are 20–100× larger and trained on the full data many times.
- Ours is 2M weights, has seen half the data once, and has a 32-letter attention window.
- 1.9 is normal for a model this small with this little training. The plain model shows the same thing.
- **The gap to the benchmark is mostly size and training time, not the architecture.** The architecture neither closes that gap nor widens it much.

### 5.3 Behaviour tests (limits set before training)

| Test | Needed | First version 4 | Long run |
|---|---|---|---|
| Memory matters | ≥ 0.05 better than intuition alone | −0.010 | **0.930 ✓** |
| Hold across blocks | ≥ 0.05 better than a memory wiped every block, at block starts | 0.457 ✓ | **0.561 ✓** |
| Feeling | feeling within 0.5 bits of the answer on later letters of a word; gap on first letters ≥ 2× that | gap 1.38 | gap 1.12 (first letters 0.71) ✗ |
| Looks build on each other | second look ≥ 0.05 better | −0.006 | 0.007 ✗ |
| Looks more when unsure | ≥ 0.5 more looks on a word's first letter | 0.58 ✓ | **0.76 ✓** (2.84 vs 2.08) |
| D reacts to surprise | D ≥ 1.5× after a spliced-in text | 0.99× | 1.00× ✗ |
| Boredom | bits fall when a line repeats | rise | no fall (2.57 → 2.70) ✗ |

**How to read the passes:**
- **"Memory matters" passes by a lot, but the baseline is weak.** Intuition alone got worse during training (5.1), so 0.93 overstates it. Against the habit model at its best (2.37), the gain is about 0.45, though with more training. The plain transformer in 5.2 is the fairer opponent, and it is still slightly ahead.
- **"Hold" is now believable.** At the start of a new block, attention can only see a few letters, so the memory from the earlier block is the only context. Last time a wiped memory was simply broken at first. Now a fresh memory costs only about 0.02 bits over its first 512 letters (5.5), so the 0.56 is mostly real carry-over.
- **Looking more when unsure is real:** word starts get 0.76 more looks than later letters.

### 5.4 How looks are used

| | Feeling | After look 1 | After look 2 | After look 3 |
|---|---|---|---|---|
| Bits of the standing guess | 3.09 | 2.050 | 2.046 | 2.052 |

| Looks used | 1 | 2 | 3 |
|---|---|---|---|
| Share of letters | 31% | 1% | 68% |

- **One look does all the work.** Looks 2 and 3 add nothing.
- **The model has learned a switch, not a scale:**
  - when sure, it stops after the one required look;
  - when not sure, it runs all three, which never helps, but it keeps paying for them.
- This fits the probe from the first run: later looks re-read the same last 3–4 letters, because what the memory asks attention for barely changes between ticks.

### 5.5 Long texts (64 texts of 4,096 letters)

Bits per letter, in stretches of 512 letters:

| Letters | 0–512 | –1k | –1.5k | –2k | –2.5k | –3k | –3.5k | –4k |
|---|---|---|---|---|---|---|---|---|
| First version 4, memory carried | 2.75 | 3.73 | 4.07 | 4.28 | 4.57 | 4.96 | 5.53 | 6.25 |
| Long run, memory carried | 2.17 | 2.05 | 2.05 | 2.00 | 1.99 | 1.99 | 1.94 | 2.02 |
| Long run, fresh memory every 1,024 | 2.17 | 2.05 | 2.06 | 2.00 | 2.01 | 1.99 | 1.96 | 2.02 |

- **The collapse is gone.** The memory keeps helping over 4,096 letters, and gets a little better as it runs.
- Carrying the memory and refreshing it every 1,024 letters give almost the same result (2.026 vs 2.032). So the trance fix did the work, not the resets.

### 5.6 How beneficial was PID?

Each group of the memory's signal is replaced by its average, one at a time. The model still runs, but can't use that group to tell one moment from another. 128 dev texts of 256 letters.

| Taken away | Answer, cost in bits | Feeling, cost in bits | Looks |
|---|---|---|---|
| nothing | (2.052) | (3.09) | 2.37 |
| P (now) | **+0.44** | +2.06 | 2.67 |
| I (built up) | +0.11 | +0.18 | 2.39 |
| D (change) | **+0.30** | **+2.81** | 2.67 |
| all three | +1.50 | +15.6 | 2.93 |

**What this says:**
- **All three now help the answer.** In the first version 4 every group seemed to hurt, but those numbers were spoiled by the trance texts.
- **P is worth the most to the answer** (0.44): it remembers the last couple of letters.
- **D is what the feeling runs on** (2.81). Without it, the feeling is about as bad as guessing letters by how common they are.
- **I gives a little** (0.11). A 64-letter memory adds some context beyond what attention sees in its 32-letter window, but not much.
- Without P and D, the model also gets less sure and looks more (2.37 → 2.67).
- The "all three" row is far outside anything the model ever saw (a feeling at 18.7 bits). Read it as "the model breaks", not as a fair cost.

**What D really is.** D does not react to surprise: after a jump to unrelated text it is 1.00×, not more. D measures how far a fast group moved during the letter, and what moves it is the letter that just came in. So D is in effect a "what just arrived" signal, not a "surprise" signal. That is why the feeling depends on it.

**Limits of this test:**
- It measures how much the trained model **depends** on each group. It doesn't show how well a model trained without that group would do.
- The overall check, the plain transformer with no memory at all, is still slightly better. So PID makes this model work, but it doesn't yet make it better than having no memory and a normal transformer.

### 5.7 Interesting behaviours

1. **A real feeling.** Without seeing the text, memory alone predicts the next letter at 2.53 bits on letters inside a word (2.98 overall on dev). Counting how often each letter appears gives about 5 bits. The answer after one look is about 1.1 bits better, so the feeling is useful but not yet what the test asked for.
2. **It thinks harder at word starts:** 2.84 looks on a word's first letter, 2.08 on later ones. That is where letters are hardest to guess.
3. **Stopping is all or nothing:** 31% of letters stop after one look and 68% run all three, with almost nothing in between.
4. **Memory carries across blocks:** it saves 0.56 bits right after attention loses its view of the past.
5. **No boredom and no planning:** a line repeated six times is not read faster. Looks re-read the same few letters instead of searching.

## 6. What it means

- **The fixes worked:** with the trance gone, version 4 is the first version whose memory clearly and steadily helps.
- **The "thinking" part is still mostly idle:** looks 2 and 3 add nothing, and D is not a surprise signal. Most of the gain comes from one look plus a memory of recent letters.
- **On bits:**
  - At this size, the model is about as good as a plain transformer, but costs much more time.
  - The distance to published numbers comes from size and training, not from this design.

**Possible next steps.** These are only ideas; none are added without your OK.
- **Make later looks worth something.** For example, let the memory change what it asks for between looks by more than it does now.
- **Make D a real surprise signal.** For example, base it on how wrong the feeling was rather than on how far the neurons moved.
- **Compare at matched compute.** Train the plain model for 24,000 steps too, to settle the comparison.

## 7. Files

- Training log: `runs/T_thoughts_four_big/log.jsonl`; midpoint checkpoint: `checkpoint_mid_13500.pt`.
- Results in `sessions/thoughts/results/`:
  - `behaviours_four_big.json`
  - `pid_value_big.json`
  - `long_text.json`
  - `train_four_big_console.log`
- Code as run: `archive/code_thoughts_four_big/`; fingerprints: `results/fingerprints_before_four_big_run.txt`.
- The plain-versus-version-4 comparison in 5.2 is exploratory. It was a one-off scoring script, not in the repository.
