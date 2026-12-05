# PlanSpell: writing by feel

A byte-level language model on enwik8 that writes most letters from a small, fixed-size memory
(**the feeling**) and rereads its text, through attention, only when the letter that just arrived
surprised it.

**Read the report first:** [docs/assignment_report.docx](docs/assignment_report.docx).

![Version 2 writing dev text: blue letters by feel, orange after looking back](docs/figures/reading.gif)

## The idea in one paragraph

A standard transformer consults its whole history for every letter it writes. People don't: they
build a feel for where the text is going, write from that feel, and look back when something
surprises them. Here the **record** is ordinary attention over the last 192 letters, read only
when asked. The **memory** is 96 neurons, each with its own small network over its last few inputs,
read out as P, I and D (how pairs of neurons move together over about 2 letters, about 64 letters,
and during this letter), like the terms of a PID controller. The memory hears only the **news**:
the letter that arrived minus the letter it expected. If the last guess paid more than 3 bits for
the letter that arrived, the memory asks the record a question and the guess is made again.
Otherwise the memory's own guess is written.

![Version 2](docs/figures/architecture_version_2.png)

## Where it stands (one seed, about 2M parameters, dev split)

| | Dev bits per letter | Looks back at |
|---|---|---|
| Version 1 (`thought_blocks_four.py`) | 1.92 | at least one look at every letter |
| Version 2 (`thought_blocks_five.py`) | 2.31 | about 1 letter in 3 |
| Plain transformer, same 192-letter window | **1.66** | every letter |

**The behaviour works.**
- Version 2 writes two-thirds of the text from memory alone.
- It looks back just after 76% of word starts, against 29% of letters later in a word.
- It stays stable over 4,096 letters.
- It passed 5 of the 7 tests set before training.

**The accuracy does not.** Version 2's attention learned only from surprised letters and became a
weak reader. Details and honest limitations are in the report and in
[sessions/thoughts/RESULTS.md](sessions/thoughts/RESULTS.md).

## Start here in the code

| File | What it is |
|---|---|
| [src/planspell/feeling.py](src/planspell/feeling.py) | **Version 2 in one readable file.** A test proves it gives the same numbers as the trained model |
| [tests/test_feeling.py](tests/test_feeling.py) | That proof, plus a check that no guess depends on later letters |
| [sessions/thoughts/train_five.py](sessions/thoughts/train_five.py) | How version 2 was trained: three phases, a rising line of surprise, one loss |
| [sessions/thoughts/behaviours_five.py](sessions/thoughts/behaviours_five.py) | The 7 tests, with pass marks written before training |
| [sessions/thoughts/plain_record.py](sessions/thoughts/plain_record.py) | The fair opponent: a plain transformer seeing the same 192 letters |
| [sessions/thoughts/pid_foresight.py](sessions/thoughts/pid_foresight.py) | Does the memory sense trouble coming? (exploratory) |
| [sessions/thoughts/RESULTS.md](sessions/thoughts/RESULTS.md) | Every result in order, wrong explanations and corrections included |

**About the names.** In the report the two designs are "version 1" and "version 2". In file names
they are "four" and "five", because they were the fourth and fifth designs of the "thoughts"
family. The earlier designs (four blocks, competing thoughts) are kept as they ran, because the
trial and error is part of the work.

## Folders

```
planspell/
├── run.py              the one way to run anything: run.py help lists the commands
├── CODING_RULES.md     the rules, and the command that checks them
├── docs/               the report, its figures, and earlier write-ups
├── src/planspell/      models and shared code (feeling.py is the readable final model)
├── sessions/           one folder per line of work: scripts, RESULTS.md, results/
├── tests/              unit, leak, reproduction and coding-rule tests
├── tools/              the rule checker
├── archive/            every earlier design, and the exact code as run for each training run
├── data/   (not in git)   enwik8
└── runs/   (not in git)   trained models and logs
```

## Running it

Needs Python 3.9+ with `torch`, `numpy`, `scikit-learn` and `matplotlib`, and `enwik8` unzipped
into `data/`.

```bash
python -I run.py help                 # every command
python -I run.py check                # tests and coding rules; must pass before trusting code
python -I run.py thoughts-train-five  # train version 2 (about 6 hours on an M1 CPU)
python -I run.py thoughts-behaviours-five
python -I run.py report-figures       # redraw the report's charts from saved results
```

## How the work was run

- **Pass marks before training.** Every test's limit is written in its script before training.
- **Fingerprints and archives.** Every script is fingerprinted, and copied to `archive/` as run,
  before each run.
- **Exploratory work is labelled.** Analysis chosen after seeing a result says so.
- **The test split is untouched.** It is kept for one final measurement.

## Adding a new model idea

Below, `my_idea` stands for your idea's name. Each step reuses what is already here, so a new
design gets a fair opponent, a leak test and the coding rules for free.

**1. Write the model** in `src/planspell/my_idea.py`.
- Use [feeling.py](src/planspell/feeling.py) as the template for the layout: one
  self-contained file with a config dataclass.
- The simplest interface is a `forward(text)` that returns log probabilities for the next letter
  at every place: `(batch, time, 256)`.
- Reuse `planspell.plain_model.Block` for attention layers.
- Give every number a name at the top of the file.

**2. Add a leak test** in `tests/test_my_idea.py` before reading any result. No guess may depend on
a later letter:

```python
def test_future_changes_nothing_before() -> None:
    """Changing letters from place 20 on must not change any guess before it."""
    model = MyIdea(MyIdeaConfig(width=32, layers=2)).double().eval()
    text = torch.randint(97, 123, (3, 40), generator=torch.Generator().manual_seed(1))
    changed = text.clone()
    changed[:, 20:] = torch.randint(97, 123, (3, 20), generator=torch.Generator().manual_seed(2))
    assert torch.allclose(model(text)[:, :20], model(changed)[:, :20], atol=1e-10)
```

**3. Make a session folder,** `sessions/my_idea/`, containing an empty `__init__.py` and two
scripts:
- **`train_my_idea.py`.** [plain_record.py](sessions/thoughts/plain_record.py) is the simplest
  complete training loop to copy. It already has:
  - the training text, `load_split("train")`, and random windows, `blocks(...)`;
  - the learning-rate schedule, `rate_at(...)`, and the fixed dev texts, `dev_texts()`;
  - checkpoints that resume after a stop: `save`/`restore`;
  - a log in `runs/<name>/log.jsonl`.
- **`behaviours.py`.** Its first lines list each behaviour you expect and the number that counts as
  a pass, **written before training**, as in
  [behaviours_five.py](sessions/thoughts/behaviours_five.py).

  Always include a fair comparison: score the trained plain transformer
  (`plain_record.load_plain()` with `chunked_bits(...)`) on the same texts. It sees the same 192
  letters and trained for the same 24,000 steps.

**4. Register the commands** in [run.py](run.py)'s `COMMANDS`, for example
`"my-idea-train": ("sessions.my_idea.train_my_idea", "train my idea")`. Then run:

```bash
python -I run.py check
```

It must pass: every test, every leak test, and the coding rules (lines ≤ 100 characters,
functions ≤ 50 lines, files ≤ 300 lines, every function typed and documented). See
[CODING_RULES.md](CODING_RULES.md).

**5. Fingerprint and archive before running,** so the run can always be checked later:

```bash
mkdir -p sessions/my_idea/results archive/code_my_idea/as_run
shasum -a 256 src/planspell/my_idea.py sessions/my_idea/*.py run.py \
  > sessions/my_idea/results/fingerprints_before_run.txt
cp src/planspell/my_idea.py sessions/my_idea/*.py run.py archive/code_my_idea/as_run/
```

Never edit `archive/`. If you change fingerprinted code later, archive the old version first.

**6. Train, then test once:**
- run `python -I run.py my-idea-train`, then the behaviours command;
- don't change the pass marks after seeing results;
- anything you decide to look at afterwards goes in a separate script whose docstring starts
  with "Exploratory".

**7. Write up** in `sessions/my_idea/RESULTS.md`, with four headings for each finding: what I
looked for, why, how, and the results (passes and failures alike). Then add a row for the idea to
the table in the [top-level README](../README.md).

**Rules of thumb:**
- Use only the train and dev splits while developing. The data loader refuses the test split; keep
  it for one final measurement.
- Train for 24,000 steps with seed 0, so the plain transformer stays a fair opponent.
- If a new idea changes shared code, run `python -I run.py check` before and after.
