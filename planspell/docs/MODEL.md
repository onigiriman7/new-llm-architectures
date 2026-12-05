# PlanSpell: final model structure

This is the model to build. It replaces [design_v2.md](../archive/2_second_design/design_v2.md). The work order is in [SESSIONS.md](SESSIONS.md).

> **Status (2026-12-02):** a specification. None of it has been built or run. Values marked *start* are first guesses, set once on dev-A and then frozen.

## 1. The model in one picture

Each byte is predicted after a **varying number of thinking ticks**. Easy bytes are spelled at once. Hard bytes get extra ticks of attention or reasoning first.

```
 bytes x_1 .. x_t
      |
   TRUNK (3 layers) ------> quick guess: "what would I say right now?"
      |                          |
      |        +-----------------+------------------+
      |        |  up to K = 3 ticks, per byte       |
      |        |  AWARENESS chooses one:            |
      |        |    wait    -> spend nothing        |
      |        |    ATTEND  -> look again elsewhere |
      |        |    REASON  -> write a new plan and |
      |        |               how far it reaches   |
      |        +-----------------+------------------+
      |                          |
   INTUITION / SPELLING (1 layer, always) <---- active plan, if still valid
      |
   256 probabilities -> cost = -log2 p(true byte)
```

Example (illustrative): `the lazy cat`

| Byte to predict | Ticks | What awareness does |
|---|---|---|
| `z` after `la` | 0 | Plan "lazy" is holding, so just spell |
| `c` after the space | 2 | Attend (what was this text about?), then reason: plan "dog", reach 4 |
| `a` after `c` | 1 | `c` contradicts "dog", so reason again: "cat", reach 3 |
| `t` after `ca` | 0 | The plan holds, so just spell |

## 2. The parts

Width d = 192 and context 512 bytes, as in the baselines already trained.

| Part | Runs | What it does | Effect on the prediction |
|---|---|---|---|
| **Trunk** | every byte | 3 ordinary transformer layers | The main understanding of the text |
| **Quick guess** | every byte, after every tick | The output matrix applied to the current state, with the plan's guess added | Feeds awareness; trains every tick to be useful |
| **Intuition** | every byte, last | 1 transformer layer that reads the state and the active plan, then a softmax | The only thing that is scored |
| **Attend** | when chosen | 1 attention + MLP block. Its query is built from the state **and** the awareness signals (section 4) | Changes the state of this byte, and what later bytes can read |
| **Reason** | when chosen | 1 block that reads the past, the old plan and whether it failed. It writes a plan and its reach | Changes this byte and the following bytes within reach |
| **Awareness** | every byte, every tick | A small MLP. It adds nothing to the prediction | Only decides who works |

Attend and Reason each have their own weights, shared across ticks.

## 3. Reasoning: a plan that learns how far ahead to reach

**A plan has three parts:**
- **M = 3 candidate vectors**, with starting weights;
- **a reach curve**, `s_1 ≥ s_2 ≥ … ≥ s_16`: how far ahead this candidate should still be trusted (each step multiplies by a learned "still valid" probability);
- **the byte where it was written.**

**Spelling it silently.** A small shared network `g(candidate, i)` gives a distribution for the i-th byte after the plan. It is run only for the byte needed, so a longer reach costs nothing extra by itself.

**Switching candidates is free.** After each byte, every candidate is reweighted by how well it predicted that byte. Another candidate takes over with no new tick. Reasoning is needed only when none of them fits.

**How the plan learns.** At sampled positions, the next 16 true bytes give two separate losses. `u` is the plain byte-frequency model.

- **Spelling:** `-log sum_m w_m · exp( sum_i a_m,i · [log g_m,i(x_i) - log u(x_i)] )`, where `a` is the reach, but never below 0.1. The floor keeps the plan learning even when its reach is short. The candidates compete inside the sum, which pushes them to be different guesses.
- **Reach:** a yes/no prediction for each byte: did the candidate beat plain frequencies by the margin (0.5 bits, *start*), given that it did so at every earlier byte?

**What changed from the first version (session 2).** It used one loss, weighted by the reach. Its best answer was reach 0, so plans never learned and stayed empty.

**When the plan is used:** the latest plan written, if its reach still covers the next byte (`s ≥ 0.5`). Otherwise intuition gets an empty plan.

**A limit:** candidates scored by the same network that spells add nothing, because the chain rule gives back the model's own prediction. A plan can help only through the extra computation and the extra training signal behind it. Session 4 tests for this.

## 4. Awareness: learning when to attend, when to reason, and when to stop

**What it sees (past only):**

| Signal | Meaning |
|---|---|
| Surprise | cost of the last byte, from the previous tick's quick guess |
| Uncertainty | entropy of the current quick guess |
| Position | how many bytes into the word this byte is (session 1 showed it matters) |
| Plan fit | how well the active plan predicted the bytes since it was written; how much reach is left |
| Self-surprise | how much the plan's silent spelling disagrees with the quick guess, *before* the byte arrives |
| Activity | 16 numbers each from the attention, intuition and plan states |
| Short memory | all of the above for the last 8 bytes |
| Long memory | running averages over about 10 and 100 bytes |

**How it learns.** It predicts the **bits saved** by each choice, using results seen in training:
- **Attend:** this byte's quick-guess cost before, minus after.
- **Reason:** summed over the bytes the plan serves, the cost without the plan minus the cost with it.

These are estimates. The attend target ignores help to later bytes, and the reason target compares with *no* plan rather than with the old one.

**How it decides:**

> Pick the choice with the most predicted bits saved per unit of compute. Do it only if that beats a price **λ**. Otherwise wait.

λ sets the **average** compute. It is tuned on dev-A to the budget, then frozen. So the budget is pooled: one byte can take 3 ticks because many take none. During training, choices are random at first and then mostly awareness's own, with 10% random so that it keeps learning.

## 5. Training in parallel, without future leaks

- **Ticks are the loop, not bytes.** At tick k, all 512 positions update together.
- **Each position reads only earlier positions, as they were after tick k−1.** The final spelling layer reads any plan written at or before its own byte.
- **The same rule works one byte at a time,** so a decoder can make the same choices. Session 2 must show that both modes give the same numbers.

**Known limits:**
- A re-plan caused by another re-plan needs one more tick. With K = 3, such chains stop at 3 within a window.
- Surprise comes from the previous tick, so a plain transformer of enough depth could also compute it. Using it as an input is a useful bias, not information the plain model can't get.
- During training all choices are computed for every position. Only evaluation saves compute, and the saving is counted in FLOPs, not seconds on this Mac.

**Losses:** final spelling + 0.3 × mean quick-guess cost + 0.1 × L_plan + awareness's error in predicting bits saved (*start* weights). The awareness loss does not flow into the other parts.

**Training order, nothing frozen:**

| Phase | Share | What is learned |
|---|---|---|
| Read | 25% | Trunk, spelling, attend ticks |
| Shadow | 15% | Quick guesses good enough to stop early |
| Reason | 35% | Plans and their reach, random choices |
| Choose | 25% | Awareness makes the choices |

Whether this order helps is not tested until the end. One run cannot show it.

## 6. What makes it more than a variable-size transformer

The opponent is **VarDepth**: the same trunk, spelling and ticks, one kind of extra block, no plan, and the best simple trigger. PlanSpell must beat it by at least one of:

1. **A lasting plan:** swapping or removing it changes the spelling and costs bits.
2. **Error as content:** scrambling the surprise signals fed to Attend and Reason costs bits, with the choices held fixed.
3. **Kinds of work:** attend and reason win on different bytes, and awareness can tell which.

If none holds, the result is an adaptive-depth transformer and will be reported as one.

## 7. Compute and fair comparison

- **Overheads are real.** Quick guesses and plan read-outs are only computed again when a byte's state or plan changes, so a byte that takes no tick pays little. The sums are in `src/planspell/compute_cost.py` and checked in session 2.

- **Unit:** one transformer block at one byte, measured in FLOPs. Base = 4 units.
- **Budget:** 1 extra unit per byte **on average**, so the plain opponent has 5 layers.
- Quick guesses, plan read-outs, candidate reweighting and awareness are all **counted**. The budget for ticks shrinks to pay for them.
- Parameters are reported too. PlanSpell has more weights than the plain model at the same compute.
