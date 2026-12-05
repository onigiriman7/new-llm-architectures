# Session 2: is the model built correctly?

Run 2026-12-02. Code: `src/planspell/`. Numbers: [build_checks.json](results/build_checks.json), earlier attempts in the same folder.

## What we were looking for
Faults that would make a later compression number false: future leaks, a decoder that could not do the same thing, wrong probabilities, wrong compute counts, or a plan that never learns.

## Why it matters
A leak makes results look better than they are. A wrong cost makes the contest unfair.

## How we did it
12 automatic tests, plus a short training check for the plan and a speed test.

## Results

| Check | Result |
|---|---|
| Changing later bytes changes no earlier output, choice or plan | **pass** |
| One byte at a time gives the same predictions and choices as all at once | **pass** (48-byte texts, tolerance 1e-5) |
| Probabilities add up to one | **pass** |
| Gradients reach every part; awareness's loss changes nothing else | **pass** |
| Compute of a block matches an independent count | **pass** |
| Reach learns: at least 4 on predictable text and twice the random text, after 300 steps | **FAIL as pre-set** (3.40 against 0.11) |
| The same after 1,500 steps (exploratory) | pass: 16.0 against 0.10 |
| Speed | 1.0–1.1 s per step in every phase (a 20M-byte run takes about 45 minutes, 80M about 3 hours) |

## Interesting and abnormal behaviour

1. **The first plan loss collapsed.** Its trivial best answer was reach 0, so plans never learned (reach 3e-24). I replaced it. Both parts of the plan now have a loss that cannot be won by giving up.
2. **The first toy text was impossible.** It repeated a different random cycle in every text, and a 300-step model scored 4.73 bits, the cost of guessing. The check was void and I changed the *text*, not the limits. A second attempt with the same limits still missed the 4-byte limit at 300 steps (3.40).
3. **Reasoning was slow at first:** 3.0 s per step, from the bookkeeping in the awareness loss. Rewriting it made every phase 1.1 s.
4. **Overhead is large.** Doing nothing costs 4.49 units per byte, because quick guesses, plan reading and the awareness decisions are counted. A budget of 5 leaves only **0.51 units, or about 0.47 attend ticks per byte**. This is a real pressure on the design.
