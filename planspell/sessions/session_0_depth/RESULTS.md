# First test, sessions 1 and 2: results

These were run on 2026-12-02 on the M1. Technical numbers are in [session1_2_analysis.json](results/analysis.json), the run log in [session1_runs.log](results/training.log), and the choices fixed before any results in [preregistration_hashes.txt](results/fingerprints_before_run.txt). Every number below comes from the reporting half of validation (dev-B, 2.5M bytes). The test split was not used.

## What we were looking for

PlanSpell can only compress enwik8 better than a plain transformer at the same compute if it moves compute to places where extra work saves the most bits. It bets on two places:

1. **Session 1:** the start of words.
2. **Session 2:** right after a letter that surprised the model, for the rest of that word.

## Why we thought it could be true

- The first letter of a word is the hardest byte to predict. SpaceByte, a published model, puts its extra layers there for that reason.
- After a surprising letter, the model's guess about the word is probably wrong, so thinking again should help with the letters that follow.

## How we tested it

- **Training:** plain transformers with 4, 5 and 6 layers, all trained the same way: 20M training bytes and the same learning rate, 0.002, the best of 3 tried. The 4- and 5-layer models have 3 seeds each and the 6-layer model has 2.
- **Measuring savings:** for every byte of validation text, the bits the 4-layer models pay minus the bits the 6-layer models pay gives how much extra compute is worth at that byte.
- **Session 1:** do first letters of words get a bigger share of those savings than their share of the text? Yes if at least 1.5× their share, no if under 1.2×.
- **Session 2:** pick 5% of mid-word bytes in three ways:
  - the most surprising for a 4-layer model;
  - where that model was most uncertain beforehand (BLT-style);
  - at random.

  Then add up the savings on the rest of each word. Surprise had to beat random by 1.5× and beat uncertainty by 10%.
- **Avoiding a bias:** the sites were picked with one 4-layer model and the savings measured with the others, so one model's chance slip could not inflate the result.

## Results

### Overall scores (bits per character, lower is better)

| Layers | Seeds | Mean |
|---|---|---|
| 4 | 2.22, 2.14, 2.29 | 2.22 |
| 5 | 2.12, 2.08, 2.07 | 2.09 |
| 6 | 2.11, 2.05 | 2.08 |

Going from 4 to 6 layers saves 0.14 bits per character on average.

### Session 1: is extra compute worth more at word starts? **No.**

| Byte type | Share of text | Share of savings | Ratio | Bits paid, 4 → 6 layers |
|---|---|---|---|---|
| First letter of a word | 13.5% | 7.6% | **0.57** | 4.50 → 4.42 |
| Later letters of a word | 55.0% | 83.0% | 1.51 | 2.03 → 1.82 |
| Spaces and punctuation | 24.1% | 8.6% | 0.36 | 1.46 → 1.41 |
| Markup | 4.4% | −0.2% | −0.05 | 0.46 → 0.46 |
| Digits | 2.2% | 0.6% | 0.26 | 3.86 → 3.82 |
| Non-English bytes | 0.8% | 0.4% | 0.53 | 4.90 → 4.83 |

- **First letters are expensive** (4.5 bits each, more than twice the average), but **extra depth hardly helps them.** They get about half their fair share of the savings.
- **Almost all of the savings (83%) land on the later letters of words.**
- **The result holds in three of the four checks** (the 5 → 6 step is unstable, see below):
  - seed pair 0: ratio 0.61;
  - seed pair 1: ratio 0.62;
  - 4 → 5 layers: ratio 0.66.

  The 5 → 6 step saved too little in total (0.015 bits per character) to give a stable ratio.
- **Pre-registered answer: No.** Session 3, which tests extra layers at word starts, is skipped as specified.

### Session 2: does a surprise point to where extra compute pays off? **Partly.**

| How the 5% of sites were picked | Savings on the rest of the word (bits) | Bytes covered | Savings per byte covered |
|---|---|---|---|
| Most surprising | 75,268 | 335,630 | 0.224 |
| Most uncertain beforehand | **89,986** | 484,014 | 0.186 |
| BLT's rule (uncertain about the next byte; extra) | 69,220 | 234,102 | **0.296** |
| Random (mean of 20 draws) | 38,019 ± 524 | 308,954 | 0.123 |

- **Surprise beats random by 1.98×,** passing the 1.5× bar. The letters after a surprise really are where extra compute pays off.
- **Surprise does not beat "uncertain beforehand": it reaches 0.84×, short of the 1.1× bar.**
  - **Where each rule fires:** 87% of the "uncertain beforehand" sites are first letters of words. Most surprise sites are later letters (53%) or first letters (39%).
  - **Why uncertainty wins on totals:** it fires at the first letter, so it covers almost the whole rest of the word. It covers 44% more bytes than surprise does.
  - **Per byte covered, surprise saves more.** BLT's own rule saves the most per byte.
- **Room left at the surprise sites:** 0.030 bits per character, above the 0.01 floor. A real test would have something to find.
- **Using the same model to pick sites and measure savings gives the same answer (Partly):** surprise 1.78× random and 0.82× uncertainty.
- **Pre-registered answer: Partly.** Re-thinking mid-word helps, but PlanSpell's surprise trigger adds nothing over the existing (BLT-style) approach on this measure. Following the plan, session 4 would run as a test of BLT-style triggers.

## What this means for the design (exploratory)

Read together, the two sessions point the same way. **Extra compute pays off once the first letter of a word has been seen, not before it.**

- Before the first letter, even the deeper model barely improves its guess.
- After the first letter, it is much better at working out the rest of the word.

For PlanSpell, this suggests making the plan **after the first letter** (or first two), not at the space before the word. A fixed "plan after the first letter" rule was **not** tested.

## Important caveat: the models are undertrained

The models score about 2.1–2.2 bits per character. Well-trained models of this kind reach about 1.1. They were still improving quickly when training stopped: the 4-layer seed 0 model dropped by 0.03 bits per character in the last 10% of training. The seeds also differ by up to 0.14.

At this stage the models are still mostly **learning to spell words**, which is exactly where extra depth helped. A better-trained model may already spell well and have more to gain on first letters, where SpaceByte, at much larger scale, found the value. **So "No" holds for small, briefly trained models on the M1, and may not hold at larger scale.**

The natural check is to train the 4- and 6-layer models about 4× longer and repeat this analysis. That would take about 3.5 hours on the M1, or much less on a rented GPU.

## Corrections (2026-12-02)

- **What this shows:** where extra *layers* help. A layer holds both attention and MLP, so it is not evidence for separate intuition or reasoning roles, as some later documents said.
- **"Plan after the first letter"** was a suggestion read off the trigger results. No such rule was tested.
- **Surprise against uncertainty:** uncertainty won on total savings because it covered more bytes. Per byte covered, the order was BLT-style next-byte uncertainty 0.296, surprise 0.224, uncertainty beforehand 0.186, random 0.123.
