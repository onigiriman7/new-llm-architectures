# PlanSpell v2: awareness as a compute allocator

> **Superseded (2026-12-02):** replaced by [MODEL.md](../../docs/MODEL.md).

This note replaces the v1 design ([PlanSpell_deep_dive.md](../0_original_idea/PlanSpell_deep_dive.md) and section 2 of [analysis_and_experiments.md](../1_first_design/analysis_and_experiments.md)). It is built on the framing agreed on 2026-12-02. The tests are in [test_plan_v2.md](test_plan_v2.md).

> **Status:** a design. Nothing in v2 has been built. The results of sessions 1 and 2 (v1) still stand and are used below.

---

## 1. The idea in one paragraph

Three parts run at every byte: **perception** reads the input, **intuition** spells the next byte, and **reasoning** holds and develops a plan for what comes next. **Awareness** does no work of its own. At each tick it decides which of the three gets the **one extra unit of compute** available, so focusing on one part means the other two run at their basic level. It decides from short- and long-term memory of what the three parts have been doing. Training follows the order in which people learn a language:

1. learn to read (perception);
2. then to imitate fluently (intuition, like shadowing);
3. then to reason (plans).

## 2. Why this can compress enwik8 better

- **The goal is fewer bits per byte than a plain transformer that uses the same compute.** A model cannot make the text more predictable. It can only predict better at some bytes for the same total work.
- **A plain transformer splits its compute the same way at every byte:** every layer does attention (perception) and MLP (intuition) work in a fixed ratio, and there is no persistent plan.
- **PlanSpell v2 bets that different bytes need different kinds of extra work,** and that a controller with memory can tell which, one tick ahead:
  - **Inside a known word:** intuition. Session 1 found that extra depth pays most on the later letters of a word.
  - **When the needed evidence is elsewhere in the context:** perception. For example, a name or tag seen earlier.
  - **When the current guess about the word or phrase has broken:** reasoning. Session 2 found that the bytes after a surprise are where extra work pays, about 2× more than at random bytes.
- **So the gain must come from allocation.** If one fixed kind of extra work were best everywhere, awareness would have nothing to add. That is what the first new test checks (T2 in the test plan).

**How it differs from close work:**

| Model | How extra compute is placed | What v2 adds |
|---|---|---|
| Plain transformer | the same everywhere, fixed ratio of attention to MLP | choosing per byte *which kind* of extra work to do |
| SpaceByte | an extra block after spaces | a learned choice instead of a rule; three kinds of work instead of one |
| BLT | a large model at patch starts, placed by forecast uncertainty | memory-based control, and a choice of kind, not only place |
| Mixture-of-Depths (2024, recalled; check) | a router picks *which tokens* get a layer | picks *which role* gets the unit, using memory of all three roles |
| CTM | ticks with steered attention and neuron history | applies its memory and steering ideas to compute allocation in a byte model |

## 3. The parts, made concrete

All sizes are for the XS scale (d = 192, context 512 bytes). A **unit** is about one transformer block of compute. The real FLOPs of each unit type are measured and matched within ±10%.

### 3.1 Base path (always on, every byte)

- **Trunk:** 3 transformer layers over the bytes. This is the basic perception and representation stage.
- **Plan read:** the intuition reads the currently *active* plan vector at no extra cost (one linear map).
- **Spelling:** 1 transformer layer, then the softmax over 256 bytes.
- **Base cost:** about 4 units per byte. A plain transformer of equal total compute has **5 layers**.

### 3.2 The three extra units (awareness gives exactly one per tick)

| Unit | Role | What one unit does |
|---|---|---|
| **P** perception | look at different inputs | One extra attention read over the whole context. Its query is **steered** by awareness's memory, so it can look somewhere the trunk did not. The result is added to the state used by intuition and reasoning. |
| **I** intuition | finish a known task quickly and well | One extra transformer block on the spelling path for this byte (more depth for the prediction). |
| **R** reasoning | change the line of reasoning | Update the plan candidates (3.3): rescore them against the current context, refine the best one, and possibly **switch** the active plan to another candidate. |

All three parts still run at their basic level whatever awareness picks, as you described. Focus adds work to one part; it never switches the others off.

### 3.3 Plan candidates (reasoning)

- Reasoning keeps **M = 4 plan candidates**, each a vector plus a score. The **active** plan is the top-scored one, and it is what intuition reads every tick.
- **An R unit:**
  1. lets every candidate attend once to the trunk states;
  2. updates all scores;
  3. refines the top candidate with a small MLP;
  4. replaces the lowest-scored candidate with a fresh proposal from the current state.
- **Switching** happens when the scores reorder. This is "diverting the reasoning head to another candidate", not rebuilding from scratch.
- **Without R focus,** candidates and scores carry over unchanged.
- **Control:** M = 1, where an R unit can only rebuild the single plan (the v1 re-plan).

### 3.4 Awareness (the allocator)

**Inputs at tick t**, used to choose the focus for the prediction of byte t+1; all are causal:

- **Current signals:**
  - the surprise of byte t, `−log2 p(x_t)`;
  - the entropy of the prediction just made;
  - **self-surprise**: how far the active plan's own spelling of the next byte disagrees with intuition's prediction (a divergence, computed before the byte is seen);
  - the focus used at t−1.
- **Activity summaries:** a 16-dimensional projection of each part's output (trunk, intuition, active plan), plus the top candidate's score margin.
- **Short-term memory:** the last 8 ticks of all of the above, kept as a window.
- **Long-term memory:** moving averages of the same features with decays 0.9 and 0.99, which cover roughly the last 10 and 100 bytes.

**Output:** three logits, one each for P, I and R. The network is a small MLP of about 2% of the model's parameters.

**How it learns:** the only signal is the next-byte loss.

- **Soft phase:** all three units are computed, and their outputs are blended with weights `softmax(logits / τ)`. The temperature τ is lowered from 1 to 0.1 over training.
- **Hard phase,** the last 20% of steps: a straight-through hard choice, with the single chosen unit used forward.
- **At evaluation:** a hard argmax, so every byte gets exactly one extra unit, with no exceptions.
- **Reported:** the BPC gap between soft and hard.
- **No load-balancing loss.** If awareness always picks one unit, that is a finding (allocation is not useful here), not something to suppress.

**Training cost:** while training, all three units run at every byte (about 7 units per byte instead of 5). Only evaluation has equal compute. This is acceptable at XS scale and is reported.

### 3.5 Curriculum (read, then shadow, then reason)

Nothing is frozen. The phases only control which focus options exist.

| Phase | Share of training | Focus options | Human analogy |
|---|---|---|---|
| Read | first 30% | P only | learn to scan the text properly |
| Shadow | next 30% | P or I | learn to imitate fluently |
| Reason | last 40% | P, I or R | learn grammar and logic |

- **Control 1:** all-at-once, with P, I and R available from the start, the same number of steps.
- **Control 2:** reversed order (reason first), to test whether the *order* matters and not just the staging.

## 4. What stays from v1

- The causal rules, the leak test, the per-byte cost dumps, the dev-A/dev-B split, the test set used once, the seeds and the noise rules.
- The plain-model results of sessions 1 and 2:
  - extra depth pays on later letters;
  - the bytes after a surprise are where extra work pays.

  They now count as early evidence for the **I** and **R** roles.
- The baselines: plain transformers at several depths (the compute curve), SpaceByte-style, and BLT-style. In v2, SpaceByte and BLT become **rule-based allocators** that use the same parts: R at spaces, or R where the forecast is uncertain. This makes them exact, matched controls.

## 5. What is deliberately not in v2 yet

- **More than one extra unit per tick (K = 2)** and a variable budget per tick. Both are later extensions.
- **Per-neuron private history** (the CTM neuron-level models). The summary memory in 3.4 is the cheaper version. Per-neuron history becomes an ablation only if memory proves useful.
- **Backtracking in generation.** It cannot be scored by BPC.
