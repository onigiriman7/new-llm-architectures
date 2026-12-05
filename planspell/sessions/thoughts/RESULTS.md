# Competing thoughts

## 1. Version 1 (2026-12-03, one seed)

**What we looked for.** Six behaviours of a mind made of 4 rival thoughts. Dopamine is the bits a thought would have saved. It feeds the thought's energy, the thought on stage tires, and the strongest holds the stage. The behaviours: hold, flip, come back, aha, boredom, wander. Limits are in `behaviours.py`, set before training.

**Why it was plausible.** If a thought's past help predicts its next help, then energy picks useful thoughts. Tiredness and dopamine then give switching, holding and returning for free.

**How.**
- 3,000 steps of habits (intuition alone), then 5,000 steps with thoughts and 25% random stage. One loss: the next letter.
- Tests on dev-A text from byte 1,000,000 on, 128 texts of 257 letters.
- Then an exploratory look inside (`inspect_one.py`, no limits).

**Results.**
- Dev bits at step 8,000: 2.133 with the mind, 2.123 by intuition alone. The mind cost 0.01 bits.
- **All six behaviours failed.**

| Behaviour | Limit | Found |
|---|---|---|
| Hold | saves ≥ 0.05 at block starts; long stretches ≥ 0.10 above shuffled | 0.026; no stretch over 32 letters |
| Flip | ≥ 0.10 more switches after a splice | −0.008 |
| Come back | ≥ 0.10 more returns if the old text goes on | 0.049, shuffled 0.039 |
| Aha | the new thought saves ≥ 0.10 bits | it lost 0.070 |
| Boredom | bits fall to ≤ 0.8× by the sixth repeat | no fall (2.74 → 2.84); a forgetful mind did the same |
| Wander | 3 conditions | 2 of 3 held: rate 0.020 and tiredness drives it. Return after surprise was 0.074 more often, short of 0.10 |

**What the look inside showed (exploratory).**
1. **Help is noise from letter to letter.** A thought's saving on one letter correlates 0.003–0.033 with its saving on the next. Energy correlates 0.008–0.032 with the next saving. So energy cannot pick the thought that will help. This is the main reason the design failed.
2. **The thought on stage costs 0.043 bits** against intuition alone. It got there through help that had already passed.
3. **A flaw: nobody also got the hold bonus of 0.5.** Only 1.5% of letters had a thought strong enough to beat it. No thought was on stage at all until step 4,000.
4. **The thoughts did differ**: their savings correlate 0.08–0.5 with each other. With hindsight, the best thought on each letter would save 0.155 bits.
5. **Ticks hardly vary**: 76% of letters use all 3.
6. **Boredom was out of reach**: a 40-letter line is longer than attention's 32-letter block, and the thoughts stored no text.

**Lessons for version 2.**
- Make help last: fixed, different memory speeds (2, 8, 32, 128 letters).
- Remove silence's hold bonus.
- Nothing else is added. The joint (merged) thoughts planned earlier were cut: merging can't be measured while a single thought doesn't help.
- New limit 9 ("lasting help"), set before training: at least 2 thoughts whose strength correlates ≥ 0.10 with their next saving.

## 2. Version 2, slim (2026-12-03, one seed)

**What we looked for.** The same six behaviours, plus three limits set before training (`behaviours_two.py`): thoughts matter, thoughts differ, and lasting help.

**Why it was plausible.** Slow thoughts change little per letter, so their help should last. Then energy could pick them.

**How.** Version 1, plus two changes: fixed memory speeds (2, 8, 32 and 128 letters) and no hold bonus for silence. Habits to step 3,000, then only the thoughts learn to step 4,500, then everything learns to step 8,000. Same seed, texts and tests as version 1.

**Results. All nine limits failed.**

| Limit | Needed | Found | Version 1 |
|---|---|---|---|
| Thoughts matter | saves ≥ 0.05 | **0.021 saved** | cost 0.012 |
| Different | ≥ 3 thoughts at ≥ 5% each; spread ≥ 1.5× | all 4 used; spread 0.55× | — |
| Lasting help | ≥ 2 thoughts with correlation ≥ 0.10 | −0.016 to 0.014 | 0.008 to 0.032 |
| Hold | ≥ 0.05 at block starts; long stretches | **0.164 saved**; no stretch over 32 letters | 0.026 |
| Flip | ≥ 0.10 more switches | 0.008 (91% of texts switch anyway) | −0.008 |
| Come back | ≥ 0.10 | 0.038, shuffled 0.064 | 0.049 |
| Aha | new thought saves ≥ 0.10 | lost 0.010 | lost 0.070 |
| Boredom | bits fall to ≤ 0.8× | no fall | no fall |
| Wander | 3 conditions | 2 of 3: rate 0.080, tiredness drives it; no return after surprise | 2 of 3 |

- Dev bits at step 8,000: 2.171 with the mind, 2.173 by intuition alone.

**What it means.**
1. **Slow memory works as memory.** The mind carried across blocks saves 0.164 bits on the first 8 letters of each block (version 1: 0.026). This is the first part of the thinking side that clearly does something.
2. **The stage still chooses blindly.** Help still doesn't last letter to letter (correlation ≈ 0), even for the 128-letter thought. The stage now just rotates: tiredness moves it about every 12 letters, and a takeover is no better than one picked by shuffled dopamine.
3. So the dopamine → energy → stage rule is the part that fails, in both versions. **Past help is not a usable signal for who should speak next.**

## 3. Do version 2's thoughts hold a word plan? (exploratory, `plan_probe.py`)

**What we looked for.** Whether a thought holds the coming letters of a word, so intuition only has to spell them out. What would count as a sign was written in the script before running.

**Why it was plausible.** The thoughts are the model's only memory past 32 letters, and a plan to spell is the original PlanSpell idea.

**How.** On the saved version 2 model, dev-A text from byte 1,000,000 on:
1. **Help along the word:** each thought's help, by the letter's position in the word (64 texts).
2. **Forced speaker:** each thought held on stage for the whole text, against nobody (64 texts).
3. **Read-out:** a linear read-out guesses the letter 1, 2, 4 or 8 places ahead, from what attention found, with and without the thoughts' synchrony. Trained on 512 texts, scored on 128 others.
   - The first try (an MLP on 128 texts) overfit: adding the thoughts made it worse. It is kept in the JSON as `first_read_out_overfit`, and this is the rerun.

**Results. No sign of a word plan.**
- **Help along the word.** Every thought's help stays within ±0.02 bits at every position. It doesn't grow through the word.
- **Forced speaker.** Thoughts 1–2 help a little on a word's first letter (0.03–0.04 bits) and not at all on later letters (−0.01 to 0.01). The 128-letter thought hurts everywhere (0.17 bits worse on first letters).
- **Read-out.** Gain from adding all thoughts, in bits:

| Letters ahead | Inside the current word | In a later word |
|---|---|---|
| 1 | 0.024 | — |
| 2 | 0.059 | 0.153 |
| 4 | 0.005 | 0.031 |
| 8 | 0.012 | 0.041 |

  - The sign set beforehand (at least 0.05 at 2–4 letters ahead inside the word, and more than in a later word) fails.
  - What the thoughts add is mostly about what follows the current word: the space and the next word's start. That looks like context ("a word ends here, something usually comes next"), not a spelled-out plan.
- **Limits.** The linear read-out is weak: from attention alone it scores 2.91 bits one letter ahead, while the model gets about 2.3. Some overfitting remains: with all thoughts, the gain is 0.13 on training texts and 0.02–0.06 on test texts. A stronger read-out could find more.

## 4. Version 3: look-ahead and a learned awareness (2026-12-03, one seed)

**What we looked for.** Whether awareness can learn who will help, and whether thoughts trained to guess coming letters hold a word plan. Three limits were set before training (`behaviours_three.py`): thoughts matter, awareness chooses, and plan. The six behaviours were tested again with the same code.

**Why it was plausible.** Versions 1–2 failed because past help doesn't predict next help. A network that reads what each thought holds now, and how surprised the mind is, might predict help where a running sum of past luck couldn't. The look-ahead loss pushes thoughts to hold coming letters, which a plan needs.

**How.** Version 2, plus:
- Each thought guesses letters 1–4 ahead from its voice alone (loss weight 0.3, then 1, 1/2, 1/3, 1/4).
- Awareness, a small network, reads each thought's synchrony and the surprise (now, built up, changing). It predicts the help that thought would give on the next letter, trained by squared error. Best prediction, less tiredness, takes the stage.

Phases, seed, texts and tests are the same as version 2.

**Results. All nine limits failed, but awareness came close.**

| Limit | Needed | Found | Version 2 |
|---|---|---|---|
| Thoughts matter | saves ≥ 0.05 | **0.037** | 0.021 |
| Awareness chooses | correlation ≥ 0.20; advantage ≥ 0.02; shuffled ≤ half | correlation 0.095 ✗; **advantage 0.022 ✓; shuffled 0.004 ✓** | — |
| Plan | read-out ≥ 0.05 at 2 and 4 ahead, more than for a later word; some thought rises ≥ 0.02 along the word | 2 ahead 0.097 but later word 0.189; 4 ahead 0.028; rise −0.002 | — |
| Hold | ≥ 0.05 at block starts; long stretches | **0.247 saved**; no long stretch | 0.164 |
| Flip | ≥ 0.10 more switches | −0.008 (99% switch anyway) | 0.008 |
| Come back | ≥ 0.10 | 0.000 | 0.038 |
| Aha | new thought saves ≥ 0.10 | 0.027 (shuffled 0.001) | lost 0.010 |
| Boredom | bits fall to ≤ 0.8× | no fall | no fall |
| Wander | 3 conditions | rate 0.38, tiredness drives it; returns after surprise less often (0.77 vs 0.81) | 2 of 3 |

- Dev bits at step 8,000: 2.157 with the mind, 2.181 by intuition alone.

**What it means.**
1. **Awareness picks better than chance, a little.** Where a thought speaks, it saves 0.022 bits more than the average thought would there. With predictions shuffled between texts, that drops to 0.004. Its correlation with help (0.095) is below the bar, but the choice it makes is real. This is the first version where the stage beats blind rotation.
2. **No single thought helps on its own.** Every thought, always heard, costs bits on average (−0.002 to −0.030). The mind's saving comes only from choosing well. With hindsight the best thought would save 0.26 bits, so awareness captures about a seventh of what is there.
3. **Takeovers now help.** When a new thought takes the stage it saves 0.027 bits, against 0.001 for shuffled takeovers. That's still short of the 0.10 aha bar.
4. **Memory got stronger.** The saving at block starts rose from 0.164 to 0.247.
5. **Still no word plan.** The look-ahead loss made the thoughts hold more about the next 2 letters (0.097 inside a word, up from 0.059). But they still hold more about the next word than about the rest of this one. Help falls along a word, not rises: thoughts help on a word's first letter and cost bits later. The fastest thought holds the most.
6. **Limits.** This is one seed, and the read-out is weak and overfits a little: one thought alone sometimes scores above all four together.

## 5. Version 4: one PID memory, a feeling first, then looks (2026-12-03, one seed)

**What we looked for.** Whether one memory, read as P (now), I (built up) and D (change), with a loss that scores every guess, learns three things. A feeling for what comes next before looking. Looks that each fetch something new. Stopping once it is sure. Seven limits were set before training (`behaviours_four.py`).

**Why it was plausible.** Version 3's thoughts helped only through memory, and awareness added little. If the feeling's guess counts in the loss, memory has to carry what is coming. If every tick costs, the model should stop when sure.

**How.**
- No rivals, stage or awareness. One memory of 96 neurons. Its pairs come in three groups of 32: P fades over 2 letters, I over 64, and D is how far a third, fast group moved over the last letter.
- Tick 0 guesses from memory alone, without seeing the text. Then up to 3 looks, stopping once confident.
- Loss: the mean over ticks of the standing guess's bits, plus 0.1 × unsureness.
- Same phases, seed and steps as version 2.

**Results. 2 of 7 limits passed, but a fault makes the memory harmful on longer texts.**

| Limit | Needed | Found |
|---|---|---|
| Memory matters | ≥ 0.05 better than intuition alone | **cost 0.010** (2.506 vs 2.495) |
| Hold | ≥ 0.05 at block starts vs a wiped memory | **0.457 ✓** (see the caveat below) |
| Feeling | within 0.5 bits on later letters of a word | gap 1.38 |
| Looks in sequence | second look ≥ 0.05 better | −0.006 |
| Confidence | ≥ 0.5 more looks on a word's first letter | **0.58 ✓** (2.83 vs 2.25) |
| D reacts | ≥ 1.5× after a splice | 0.99× |
| Boredom | bits fall | bits rise (2.81 → 3.04) |

**The fault: the memory turns harmful the longer it runs.** Exploratory checks after the tests:

| Letters since a fresh memory | 0–128 | 128–256 | 256–384 | 384–512 | 512–640 | 640–768 | 768–896 | 896–1024 |
|---|---|---|---|---|---|---|---|---|
| Saved, test texts (64 × 1,024 letters) | 0.03 | −0.01 | −0.08 | −0.18 | −0.49 | −0.59 | −0.69 | −0.97 |
| Saved, training text (64 × 1,024 letters) | −0.11 | −0.34 | −0.58 | −0.83 | −1.20 | −1.39 | −1.59 | −1.64 |

- The memory's sizes stay steady over 4,096 letters, so nothing blows up. Its state just drifts somewhere the model can't use.
- It happens on training text too, so it isn't overfitting.
- **Correction (2026-12-04): this cause was wrong; see §6.** The real cause was a trance: a sure feeling skipped all looks, the memory froze, and the text stayed stuck.
- **Likely cause (wrong):** in training, each stream's memory starts fresh once and runs on for about 320,000 letters while the weights change. So the model learned to use a memory shaped by many past weights. With the final weights, a fresh memory goes somewhere else, which it never trained on. Versions 1–3 used the same streams and were only tested on 256-letter texts, so they may have this too.
- **Fix to try:** restart some streams with a fresh memory regularly during training, so the model learns the path a fresh memory takes under its current weights.
- **Caveat on Hold:** it passes because a freshly wiped memory is very bad on its first letters, not because the carried memory holds anything useful.

**What P, I and D are worth (exploratory, `pid_value.py`).** Each group is replaced by its average, on the 128 test texts of 256 letters:

| Removed | Answer, change in bits | Feeling, change in bits |
|---|---|---|
| P | **−0.14** (better) | +0.29 |
| I | **−0.12** (better) | −0.03 |
| D | **−0.18** (better) | **+0.95** |
| All three | −0.01 | +2.99 |

- **For the feeling, the memory is real:** without P, I and D, the feeling gets 3 bits worse. D carries the most (0.95), P some (0.29), and I nothing.
- **For the final answer, each group hurts on its own.** Removing any one helps, and removing all three changes nothing. Taken with the fault above, the drifting memory sends intuition wrong signals.
- So nothing here can say yet whether PID helps the answer. That needs the fix first.

**Also seen.** The looks re-read the same last 3–4 letters every time (exploratory, checkpoint at step 5,000). The memory's push on attention barely changes between ticks, so looks 2 and 3 add nothing.

# Sixth: version 4, the long run

2026-12-04. Full write-up: `ANALYSIS_v4_big.md`.

**What we looked for.** Version 4 with the fault fixed, trained three times as long (24,000 steps, 6.8 hours), and how close it gets to the benchmark.

**Why.** The fault in §5 was not drift. In 5 of 32 test texts a sure feeling skipped every look, so the memory stood still, the same sure feeling came back, and the text was stuck at about 8 bits per letter. The other texts gained about 0.2 bits per letter the whole way.

**How.** Every letter now looks at least once. Each stream also gets a fresh memory every 1,024 letters. The model, loss and limits are otherwise unchanged. Code as run: `archive/code_thoughts_four_big/`.

**Results. 3 of 7 limits passed: memory matters (0.93, against a weakened intuition), hold (0.56) and looking more when unsure (0.76). The feeling, looks building on each other, D reacting and boredom failed.**
- **Dev bits 1.918**, the best so far. A plain 4-layer transformer of similar size is still 0.02–0.06 better, after 13 minutes against 6.8 hours.
- **The collapse is gone:** over 4,096 letters bits stay flat at about 2.0 (the first run reached 6.25).
- **PID helps the answer:** without P it costs 0.44 bits, without D 0.30, without I 0.11. The feeling runs on D (2.81) and P (2.06).
- **D tracks the letter that just arrived, not surprise.**
- **Looks 2 and 3 add nothing:** 31% of letters stop after one look and 68% run all three.

# Seventh: version 5, look back only when surprised

2026-12-05. On the write-up page this is "version 2" of the feeling design.

**What we looked for.** Can the model write most letters from its memory and look back at the text only when the letter that just arrived surprised it, without losing accuracy?

**Why.** Version 4 looked at every letter, and looks added little. Its trance (§6) came from a gate that trusted the model's own confidence. Here, surprise comes from the real text: the bits the last answer paid for the letter that arrived.

**How.** `src/planspell/thought_blocks_five.py`, `train_five.py`, `behaviours_five.py`, `plain_record.py`. Code as run: `archive/code_thoughts_five/as_run/`.
- **The record:** attention over the last 192 letters.
- **The memory:** version 4's 128 neurons, moved once per letter by news only (the embedding of the letter minus the embedding it expected), and once more if it looked.
- **The rule:** look only if surprise exceeds 3 bits.
- **Training:** 24,000 steps (5.8 hours). Phases: reading, memory only, together. The line rose from 0 to 3 bits between steps 6,000 and 15,000.
- **The loss:** the bits of the feeling, the answer, and 4 letters spelled ahead from memory within a word.
- **The fair opponent:** a plain 4-layer transformer with the same 192-letter window, the same steps, and scored the same way (36 minutes).
- **The limits:** set before training, in `behaviours_five.py`.

**Results. 5 of 7 limits passed. The behaviour appeared; accuracy did not.**

| Limit | Needed | Found |
|---|---|---|
| 1. Carried memory beats a fresh one (every letter looks) | ≥ 0.05 bits | **0.57 ✓** |
| 2. Writes by feel | looks ≤ 40%, cost ≤ 0.05 | **35%, −0.32 ✓** (see caveat) |
| 3. Word starts look more | ≥ 2× the third-and-later letters | **2.6× ✓** (76% vs 29%) |
| 4. Spells from memory | gap ≤ 0.5 on fourth-and-later letters | **0.03 ✓** (see caveat) |
| 5. No trance over 4,096 letters | no 512 stretch > first + 0.10 | **✓** (2.37 falls to 2.18) |
| 6. A splice brings looks | ≥ 2× unspliced | 1.7× ✗ (57% vs 34%) |
| 7. No worse than plain, same window | ≤ plain | **2.43 vs 1.73 ✗** |

- **Dev bits 2.314**: worse than version 4 (1.918), and 0.65 bits worse than the plain transformer with the same window (dev 1.663).
- **The plain transformer with 192 letters is much stronger than the 32-letter plain one** that versions 1–4 were compared with (about 1.9). Version 4's "0.02–0.06 behind plain" was against a weaker opponent.
- **The feeling writes:** it is 0.02–0.03 bits from the answer, so the looks barely change the guess.
- **Long text works:** bits fall over 4,096 letters, and looks stay at about 31–34%. The trance is gone.
- **Caveat on 2 and 4:** both measure against the model looking at every letter. That got worse during training (2.30 at step 6,000, 2.67 at the end), so these passes partly reflect a weak baseline.
- **Why the reader weakened (likely, not tested):**
  - attention learned only from the surprised third of letters;
  - intuition was shared with the feeling, which is graded on every letter;
  - nothing trained reading on its own after step 3,000 (attention alone ended at 4.55 bits, against 2.51 after the habits).
- **Next to try:** train with a random line per stream (0 to about 6 bits) and some random looks, so reading stays strong. Probe whether D predicts the next letter's surprise better than the answer's entropy (no training needed).

**Does D warn of surprise before it comes? (exploratory, `d_foresight.py`, limits set before running; control `d_foresight_controls.py` added after)**
- **Setup:** version 5 at its own line, on 96 dev-A texts of 1,024 letters (seed 29), memory carried, the first 64 letters left out.
- **Trouble:** a letter costing the answer over 3 bits (31% of letters).
- **Scoring:** logistic fits on 48 texts, scored on the other 48 by area under the curve (AUC; 0.5 is chance).

| Limit | Needed | Found |
|---|---|---|
| 1. Size of D alone warns of next-letter trouble as well as the answer's entropy | AUC ≥ entropy's | 0.60 vs 0.85 ✗ |
| 2. D adds to entropy, surprise and looked, next letter | +0.02 | −0.001 ✗ |
| 3. D adds, two letters ahead | +0.02 | **+0.11 ✓** (0.58 → 0.70) |

- **For the next letter, the model's own doubt says everything D does.**
- **Two letters ahead, D adds information:**
  - +0.11 on its own;
  - **+0.04** when the letter just read and its place in the word are given to both sides (0.67 → 0.71; checked after the fact).
  - So most of the first gain was just which letter had arrived, but some survives.
- **D's size is mostly reaction:** it correlates 0.60 with the surprise of the letter just read.
- **Not yet shown:** that D is special. P, I or a plain recurrent state might foresee as well; that is the next check.

**Is D special, or would P, I or the whole memory warn as well? (exploratory, `pid_foresight.py`, limits set before running)**

**Setup:** the same texts, split and probes as the control above. Both sides know:
- the answer's entropy;
- the surprise of the letter just read;
- whether it looked;
- the letter itself and its place in its word.

Each readout is added in turn. Gain is in area under the curve.

| Added | Next letter | Two ahead | Three ahead |
|---|---|---|---|
| P (32 pairs) | +0.000 | +0.037 | +0.040 |
| I (32 pairs) | −0.000 | +0.044 | +0.026 |
| D (32 pairs) | +0.000 | +0.043 | +0.037 |
| P, I and D (96) | −0.001 | **+0.070** | **+0.058** |
| The 96 neurons themselves | +0.000 | +0.063 | +0.054 |
| Baseline, nothing added | 0.859 | 0.667 | 0.598 |

| Limit | Needed | Found |
|---|---|---|
| 1. D is special (two ahead) | ≥ 0.02 over P and I | 0.043 vs 0.037 and 0.044 ✗ |
| 2. The readout keeps the foresight (two ahead) | P, I and D ≥ neurons − 0.01 | 0.070 vs 0.063 ✓ |

- **D is not special.** P, I and D each warn about equally, two and three letters ahead.
- **The early warning belongs to the memory as a whole,** and the PID readout keeps all of it, slightly more than the raw neurons.
- **Still untested:** whether a plain recurrent memory (a GRU) foresees as well. That needs a model trained with one.
