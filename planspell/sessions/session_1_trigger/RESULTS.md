# Session 1: which signal should trigger extra work?

Run 2026-12-02 on saved per-byte costs. No training. Numbers: [trigger.json](results/trigger.json), [followup.json](results/position_followup.json). Script and plan fingerprints from before the run: [hashes_before_run.txt](results/fingerprints_before_run.txt).

## What we were looking for
The best simple signal for "the next byte deserves extra work". The variable-depth opponent needs it, so that PlanSpell has a fair contest.

## Why it might be true
Two signals are natural: how surprising the last byte was, and how uncertain the model is about the next one.

## How we did it
- One 4-layer model (seed 2) chose 20% of the bytes. The savings (4 → 6 layers) were measured with the other seeds.
- Every rule picked the same number of bytes. Fitted rules learned on dev-A and were scored on dev-B.
- Intervals resample the text. They do not cover retraining.

## Results

**Pre-set check: passed.** Surprise added **10.1%** (95% interval 9.1–11.4%) to uncertainty. The bar was 5%.

| Rule | Share of all savings captured (20% of bytes) |
|---|---|
| Random | 20.0% |
| Uncertainty, highest first | 23.6% |
| Surprise, highest first | 31.7% |
| Surprise, fitted | 31.6% |
| Uncertainty, fitted | 42.1% |
| **Both, fitted** | **46.4%** |

- **"Most uncertain first" is a poor rule.** Extra depth helps most at fairly high uncertainty and much less at the very top. 63% of its picks are first letters, which depth barely helps.
- **Surprise beats uncertainty as a raw rule, but not once both are fitted.**

**Exploratory follow-up, done after seeing that result.** Is surprise only standing in for position in the word?

| Model that chose the bytes | Surprise adds to uncertainty | Surprise adds to uncertainty + position in word |
|---|---|---|
| seed 0 | 11.4% | −0.5% |
| seed 1 | 16.2% | 8.4% |
| seed 2 | 10.1% | 3.6% |

- Adding **position** to uncertainty captured more than adding surprise did, in all three seeds (47.3, 41.4 and 49.8% against 41.9, 39.1 and 46.4%).
- Once position is known, what surprise adds is small and unsteady. Two of three seeds fall under the 5% bar.
- The last rule has 3,600 bins, so a little of its shortfall may be overfitting on dev-A.

## What it means
- Part of surprise's value is **position in the word**. It is not shown to be a special trigger.
- The fair opponent should use uncertainty **and** position, and may use surprise too.
- MODEL.md's awareness signals do not include position in the word. Without it, awareness could lose to a simple rule for a trivial reason.

## Limits
- The models are undertrained (about 2.1–2.2 bits per byte).
- "Savings" is extra depth at every byte. It is not a plan or a second look.
- dev-B had been used before.
