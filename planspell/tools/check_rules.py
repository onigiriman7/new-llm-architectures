"""Enforce the automatic part of CODING_RULES.md on every Python file outside the archive."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterator, Union

PROJECT = Path(__file__).resolve().parents[1]
FOLDERS = ["src", "sessions", "tests", "tools"]
MAX_LINE, MAX_FILE, MAX_FUNCTION, MAX_ARGUMENTS, MAX_NESTING = 100, 300, 50, 5, 3
SNAKE = re.compile(r"^_{0,2}[a-z][a-z0-9_]*$")
CAPWORDS = re.compile(r"^_?[A-Z][A-Za-z0-9]*$")
CONFUSING_NAMES = {"l", "O", "I"}
NESTING = (ast.If, ast.For, ast.While, ast.With, ast.Try)
Function = Union[ast.FunctionDef, ast.AsyncFunctionDef]
Problem = tuple[int, str]


def python_files() -> list[Path]:
    """Return every file the rules apply to."""
    found = [PROJECT / "run.py"]
    for folder in FOLDERS:
        found += sorted((PROJECT / folder).rglob("*.py"))
    return found


def check_text(lines: list[str]) -> Iterator[Problem]:
    """Check line and file length, tabs and trailing spaces."""
    if len(lines) > MAX_FILE:
        yield 1, f"file has {len(lines)} lines (limit {MAX_FILE})"
    for number, line in enumerate(lines, 1):
        if len(line) > MAX_LINE:
            yield number, f"line has {len(line)} characters (limit {MAX_LINE})"
        if "\t" in line or line != line.rstrip():
            yield number, "tab or trailing space"


def nesting_depth(node: ast.AST, depth: int = 0) -> int:
    """Return how deeply blocks are nested inside a node; an elif is not a deeper level."""
    deepest = depth
    for child in ast.iter_child_nodes(node):
        is_elif = isinstance(node, ast.If) and isinstance(child, ast.If) and [child] == node.orelse
        step = 1 if isinstance(child, NESTING) and not is_elif else 0
        deepest = max(deepest, nesting_depth(child, depth + step))
    return deepest


def check_function(node: Function) -> Iterator[Problem]:
    """Check one function's name, docstring, types, size and defaults."""
    arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
    named = [a for a in arguments if a.arg not in ("self", "cls")]
    length = (node.end_lineno or node.lineno) - node.lineno + 1
    if not SNAKE.match(node.name):
        yield node.lineno, f"function name {node.name!r} is not snake_case"
    if ast.get_docstring(node) is None:
        yield node.lineno, f"{node.name} has no docstring"
    if node.returns is None or any(a.annotation is None for a in named):
        yield node.lineno, f"{node.name} is missing type annotations"
    if length > MAX_FUNCTION:
        yield node.lineno, f"{node.name} has {length} lines (limit {MAX_FUNCTION})"
    if len(named) > MAX_ARGUMENTS:
        yield node.lineno, f"{node.name} takes {len(named)} arguments (limit {MAX_ARGUMENTS})"
    if nesting_depth(node) > MAX_NESTING:
        yield node.lineno, f"{node.name} nests blocks deeper than {MAX_NESTING}"
    defaults = [d for d in node.args.defaults + node.args.kw_defaults if d is not None]
    if any(isinstance(d, (ast.List, ast.Dict, ast.Set, ast.Call)) for d in defaults):
        yield node.lineno, f"{node.name} has a mutable or computed default"


def check_import(node: Union[ast.Import, ast.ImportFrom]) -> Iterator[Problem]:
    """Check that imports are explicit and one per line."""
    if isinstance(node, ast.Import) and len(node.names) > 1:
        yield node.lineno, "import one module per line"
    if any(alias.name == "*" for alias in node.names):
        yield node.lineno, "star import"


def check_statement(node: ast.AST) -> Iterator[Problem]:
    """Check one statement for forbidden constructs."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        yield from check_function(node)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        yield from check_import(node)
    elif isinstance(node, ast.ClassDef):
        if not CAPWORDS.match(node.name) or ast.get_docstring(node) is None:
            yield node.lineno, f"class {node.name} needs a CapWords name and a docstring"
    elif isinstance(node, ast.ExceptHandler):
        broad = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
        if node.type is None or broad:
            yield node.lineno, "catch a specific exception"
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        yield node.lineno, "global or nonlocal state"
    elif isinstance(node, ast.Name) and node.id in CONFUSING_NAMES:
        yield node.lineno, f"confusing name {node.id!r}"


def check_one_per_line(tree: ast.AST) -> Iterator[Problem]:
    """Check that no two statements share a line."""
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list) or not block:
                continue
            lines = [item.lineno for item in block]
            if len(set(lines)) < len(lines) or lines[0] == getattr(node, "lineno", 0):
                yield lines[0], "one statement per line"


def check_library(path: Path, tree: ast.AST) -> Iterator[Problem]:
    """Check rules that depend on where the file lives."""
    inside_library = PROJECT / "src" in path.parents
    for node in ast.walk(tree):
        if inside_library and isinstance(node, ast.Assert):
            yield node.lineno, "raise an error instead of assert"
        if inside_library and isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                yield node.lineno, "use logging instead of print"
        if path.name != "run.py" and isinstance(node, ast.Attribute):
            if node.attr == "path" and isinstance(node.value, ast.Name) and node.value.id == "sys":
                yield node.lineno, "only run.py may change sys.path"


def check_file(path: Path) -> list[Problem]:
    """Return every problem in one file."""
    source = path.read_text()
    tree = ast.parse(source)
    problems = list(check_text(source.splitlines()))
    if ast.get_docstring(tree) is None:
        problems.append((1, "module has no docstring"))
    for node in ast.walk(tree):
        problems += check_statement(node)
    problems += check_one_per_line(tree)
    problems += check_library(path, tree)
    return sorted(problems)


def report() -> list[str]:
    """Return one line per problem in the whole project."""
    return [
        f"{path.relative_to(PROJECT)}:{line}: {message}"
        for path in python_files()
        for line, message in check_file(path)
    ]
