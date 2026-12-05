# New LLM architectures

Experiments with new language-model architectures. Each idea lives in its own folder, with its own
README, code, tests and results, so ideas never depend on each other.

## Ideas

| Folder | Idea | Status |
|---|---|---|
| [planspell/](planspell/) | **Writing by feel.** A byte-level model whose small neuron memory writes most letters; attention rereads the text only when a letter surprises it | Studied, two versions trained on enwik8. Report: [planspell/docs/assignment_report.docx](planspell/docs/assignment_report.docx) |
| [ama/](ama/) | **Asynchronous multimodal architecture.** Domain MLPs served as parallel microservices behind an operator gate | Early prototype; some services not committed yet |

## Layout

```
new-llm-architectures/
├── README.md        this file: the list of ideas, and how to add one
├── LICENSE
├── planspell/       one idea: its own README, code, tests, results
└── ama/             another idea
```

## Adding a new model idea

1. **Give it a folder** at the top level, named for the idea (`my_idea/`). Nothing in it may
   import from another idea's folder. Copy what you need instead, so each idea can be read, run
   and deleted on its own.
2. **Start its README with four things:**
   - the idea in one paragraph;
   - why it might work;
   - how you will test it, with the result that would count as success, written *before* you
     train anything;
   - how to run it.
3. **Keep large files out of git.** Datasets, checkpoints and logs go in folders listed in the
   idea's `.gitignore` (PlanSpell uses `data/` and `runs/`).
4. **Add a row to the table above** with the idea's status, and keep it current: planned,
   building, trained, studied or abandoned.

**For a byte- or character-level language model on enwik8, the easiest start is inside
`planspell/`**:
- it already has the data loader, a fair plain-transformer opponent, leak tests and
  coding-rule checks;
- its README has a step-by-step guide:
  [planspell/README.md → Adding a new model idea](planspell/README.md#adding-a-new-model-idea).

Start a new top-level folder when the idea needs different data, a different language or a
different setup (as `ama/` does).
