# PlanSpell: sessions

The work order for [MODEL.md](MODEL.md). It replaces [test_plan_v2.md](../archive/2_second_design/test_plan_v2.md). Each session answers one question.

**Why so few runs:** most checks switch parts on and off **inside one trained model**. The same weights are used on both sides, so seed noise mostly cancels. Only session 5 compares separately trained models.

| # | Question | Training | Time on the M1 |
|---|---|---|---|
| 0 | Where does extra depth pay? | done | done |
| 1 | Which signal should trigger extra work? | **done** | [result](../sessions/session_1_trigger/RESULTS.md) |
| 2 | Is the model built correctly? | smoke runs only | coding + ~15 min |
| 2.5 | Which design settings? | a few small runs | decided in session 2.5 |
| 3 | Train the one switchable model | 1 run | about 2–4 h (a guess until session 2) |
| 4 | What does each block contribute? | none | under 1 h (guess) |
| 5 | Does it beat the fair opponents? | 3 runs, up to 9 | set after session 2 |
| 6 | Is it better than its rivals, and final? | only if 5 wins | set then |

**Shared rules:** train on the first 90M bytes. Choose on dev-A, report on dev-B; dev-B was already used in session 0, so sessions 1–4 are exploratory. The test set is used once, in session 6. A block counts only if it is worth at least **0.01 bits per byte** and the 95% interval (resampling 512-byte windows) excludes zero. That interval covers the text, not retraining.

---

## Session 0 (done): where does extra depth pay?

Plain 4-, 5- and 6-layer models. 83% of the 4→6 layer savings fell on later letters of words, and 8% on first letters. Surprise sites saved 1.98× random but 0.84× forecast uncertainty. This is about **depth**. It says nothing about attention versus reasoning. [Results and corrections](../sessions/session_0_depth/RESULTS.md).

## Session 1: which signal should trigger extra work?

- **Why:** PlanSpell's opponent needs the best simple trigger, or the contest is unfair.
- **Do:** on the saved per-byte costs, choose 20% of bytes by last-byte surprise, next-byte uncertainty, both combined (fitted on dev-A), or at random. Compare the next-byte savings (4 → 6 layers) on dev-B. Pick sites with one 4-layer seed and measure with the others.
- **Decides:** VarDepth's trigger. If surprise adds under 5% to uncertainty, surprise is not a special trigger. It may still help as an input (session 4).
- **Cannot stop the project:** it says nothing about plans.

## Session 2: is the model built correctly?

- **Do:** write the model, then check:
  1. changing future bytes changes no earlier output, choice or plan;
  2. **parallel and one-byte-at-a-time modes give the same probabilities** on 200 bytes;
  3. probabilities sum to 1;
  4. compute is counted correctly;
  5. the plan loss can make the reach long on repeated text and short on random bytes;
  6. speed and memory on the M1.
- **Decides:** stop and fix if any of 1–5 fails. If session 3 would take more than 6 hours, cut its bytes before starting.

## Session 2.5: which design settings?

- **Why:** the big run should not start on guessed settings. At this scale, the loss of separate models differs by up to 0.1 bits between seeds, so a small between-run difference cannot settle a setting. Most settings are therefore settled **inside one model, without retraining**.
- **2.5a, one reference run** (20M bytes, seed 0, default settings), then evaluation-only sweeps on dev-A:
  | Setting | How it is settled |
  |---|---|
  | Maximum ticks (3) | allow only 0, 1, 2, 3 |
  | Average budget | price λ swept over several budgets |
  | Maximum reach (16) | reach cut to 1, 4, 8, 16 |
  | Candidates (3) | use only the top one |
  | Memory and signals | refit awareness's small network without each group |
  | Margin | read off the reach it learned |
- **2.5b, up to 4 small variant runs** (8M bytes) only for settings that need training: plan-loss weight (0.1 vs 1.0), number of ticks trained (3 vs 2), candidate number (3 vs 1), awareness loss weight. Each is judged by its own internals (does the plan help, does awareness choose, is anything collapsing), not by small loss differences.
- **Rule for changing a default:** a variant must beat the default by at least 0.05 bits on the same seed **and** improve its internal measures. Otherwise the default stays.
- **Decides:** the settings of session 3.

## Session 3: train the one switchable model

- **Do:** one seed, 80M bytes, the four phases in MODEL.md, learning rate 0.002. Save per-byte costs and choices.
- **Why 80M:** at 20M bytes the plain models were at 2.1–2.2 bits and still falling quickly, so nothing about them is stable.
- **Look at:** the learning curve, average reach, ticks per byte, and whether awareness always picks the same thing.
- **Decides:** if the model is still falling by more than 0.02 bits in the last 10%, session 4 is read as "early training".
- **One repeat allowed,** declared now: if the plan is unused (removing it costs under 0.005 bits), double the plan loss and rerun once.

## Session 4: what does each block contribute?

No training, except refitting awareness's small MLP. Each row changes one thing at the **same average compute**, unless stated.

| Block | Change | Keep it if |
|---|---|---|
| **Attend** | remove, compare with the bytes' cost before the tick | saves bits per unit better than waiting; best on repeated words |
| **Reason / plan** | remove; give another position's plan; scramble | removing costs ≥ 0.01, and a swapped plan changes the spelling |
| **Learned reach** | fixed reach of 1, 4, 8, 16 | learned beats every fixed reach; reach is longer where the future is predictable |
| **Candidates** | 1 of 3, no reweighting | reweighting beats a single candidate by ≥ 0.01 |
| **Surprise as input** | scramble the signals into Attend and Reason, choices held fixed | scrambling costs ≥ 0.01 |
| **Awareness** | random; uncertainty rule; "attend only"; "reason only" | beats all four |
| **Memory** | refit awareness with no memory, short only, both | memory beats none |
| **Variable ticks** | same number of ticks for every byte | variable beats fixed by ≥ 0.01 |

- **Rivals as rules, in the same model:** reason after spaces (SpaceByte-like), reason where uncertainty is high (BLT-like). These are stand-ins, not the published models.
- **Decides:** drop each block that fails. If the plan, the surprise input **and** the kinds of work all fail, PlanSpell is an adaptive-depth transformer: stop and write that up.
- **Limit:** these are within-model tests. Removing a part from a model trained with it can overstate its value, so session 5 is still needed.

## Session 5: does it beat the fair opponents?

- **Do:** train from scratch at equal bytes and equal evaluation compute (within 3%):
  1. PlanSpell with the surviving blocks;
  2. **VarDepth**, one kind of block, and awareness limited to uncertainty, position in the word and surprise (session 1);
  3. plain 5-layer.
- **Learning rate:** 0.002 for all. If PlanSpell loses narrowly, note that it was not tuned.
- **One seed first.** PlanSpell must lead **both** opponents to continue. Then run two more seeds of each.
- **Win:** the mean lead is at least 0.01 bits and twice the seed spread, and every seed agrees.
- **Otherwise:** "no clear win". A lead smaller than the spread is **not** a win. The 4-layer seeds differed by up to 0.14 at 20M bytes, so a small gain may stay undecided here.

## Session 6: final checks (only if session 5 wins)

1. **Curriculum:** the phases in order against everything at once.
2. **Rivals:** SpaceByte and BLT-style models trained properly, at equal compute.
3. **Larger size,** which probably needs a rented GPU.
4. **Test set, once.**
5. **Literature check** before any claim of novelty: adaptive computation time, early exit, Mixture-of-Depths, PonderNet, BLT, SpaceByte, H-Net.
