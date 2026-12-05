# Coding rules

Run this before trusting or committing any code. It must print no problems:

```bash
../../continuous-thought-machines/.venv/bin/python -I run.py check
```

## Checked automatically

| Rule | Limit |
|---|---|
| Line, function and file length | 100 characters, 50 lines, 300 lines |
| Arguments per function, nested blocks | 5, 3 |
| Types | every argument and return value is annotated |
| Docstrings | every module, class and function |
| Names | `snake_case` functions, `CapWords` classes, never `l`, `O` or `I` |
| Imports | explicit, one module per line, no `*` |
| Statements | one per line |
| Errors | catch specific exceptions; library code raises, never asserts |
| State | no `global`, no mutable or computed defaults |
| Output | library code logs, never prints |
| Paths | only `run.py` changes `sys.path` |
| Test set | the loader refuses it |
| No future leaks | the plain model's outputs never depend on later bytes |
| Results | the code still reproduces every recorded number exactly |
| Originals | every file fingerprinted before a run is kept unchanged |

Types are required, but nothing checks yet that they are *correct*. That needs a type checker such as mypy.

## Checked by the reader

1. **One job each.** A function does one thing, and its name says what.
2. **Shared code lives in `src/planspell/`.** A session holds only what is special to it.
3. **No unexplained numbers.** Give each one a name at the top of the file.
4. **Decide before looking.** Write the rule and limit in the session's script, then fingerprint the script and plan before running it.
5. **Mark what came after.** Analysis written after seeing results says EXPLORATORY in its first line.
6. **Never rewrite history.** If fingerprinted code changes, the original goes to `archive/` first.
7. **New models** get a leak test before any result is read.
