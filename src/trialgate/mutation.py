"""Test the grader: plant three kinds of wrong code and check the tests reject each.

A gate is software, and a gate with a blind spot does not fail one verdict, it
waves through every strategy that lands in the blind spot. The test suite that
guards the gates therefore needs its own check: break a gate on purpose and see
whether a test goes red. Three kinds of break, the ones that slip through most
often:

- ``constant``: a number in the code changes (a threshold, an index, a divisor);
- ``branch``: an ``if`` / conditional expression takes the other side, or an
  ``and`` becomes an ``or``;
- ``boundary``: a comparison moves by one step (``<`` becomes ``<=`` and back).

Each mutant is a copy of the package with exactly one such change, run against
the chosen tests in a subprocess. A mutant is *caught* when the tests fail (or
hang past the timeout, or the code stops importing) and *survived* when every
test still passes -- a survivor is a wrong gate the suite would have approved.
A survivor can also be an equivalent change (one that cannot alter behaviour);
the report lists each with file and line so that can be judged.

    trialgate mutation-check src/trialgate/gates.py --tests tests/test_gates.py

Exit status is 0 only when every kind caught everything (or the catch rate is at
least ``--min-score``), so it can sit next to the test run in CI. The original
file is never touched: mutants live in a temporary copy that shadows the
package through PYTHONPATH.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("constant", "branch", "boundary")

_BOUNDARY_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
}

_OP_TEXT = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


@dataclass(frozen=True, slots=True)
class Mutant:
    """One planted change: where it is, what it does, and the whole mutated file."""

    kind: str
    line: int
    description: str
    source: str


@dataclass(frozen=True, slots=True)
class MutantResult:
    mutant: Mutant
    caught: bool
    how: str  # "tests failed", "timeout", or "tests passed"


@dataclass(frozen=True, slots=True)
class MutationReport:
    target: str
    results: tuple[MutantResult, ...]
    min_score: float = 1.0
    kinds: tuple[str, ...] = KINDS
    baseline_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    def of_kind(self, kind: str) -> list[MutantResult]:
        return [result for result in self.results if result.mutant.kind == kind]

    def score(self, kind: str | None = None) -> float:
        pool = self.results if kind is None else self.of_kind(kind)
        return 1.0 if not pool else sum(r.caught for r in pool) / len(pool)

    @property
    def passed(self) -> bool:
        # A kind with no mutant sites proves nothing about that kind, so it
        # cannot count as "all caught".
        if any(not self.of_kind(kind) for kind in self.kinds):
            return False
        return all(self.score(kind) >= self.min_score for kind in self.kinds)

    def summary(self) -> str:
        lines = []
        for kind in self.kinds:
            pool = self.of_kind(kind)
            caught = sum(result.caught for result in pool)
            if not pool:
                lines.append(
                    f"NONE  {kind}: no place in the target to plant one -- "
                    "widen the target or its --name filter"
                )
                continue
            ok = caught / len(pool) >= self.min_score
            lines.append(f"{'OK  ' if ok else 'FAIL'}  {kind}: caught {caught} of {len(pool)}")
            for result in pool:
                if not result.caught:
                    lines.append(
                        f"        SURVIVED {self.target}:{result.mutant.line}  "
                        f"{result.mutant.description}"
                    )
        lines.extend(self.notes)
        lines.append(
            "ALL THREE KINDS CAUGHT" if self.passed else "TESTS MISSED A PLANTED WRONG GATE"
        )
        return "\n".join(lines)


# --- generating mutants ---------------------------------------------------------


@dataclass(slots=True)
class _Site:
    kind: str
    node: ast.AST
    line: int
    description: str
    apply: Callable[[], None]
    revert: Callable[[], None]


def _collect_sites(tree: ast.Module, names: frozenset[str] | None) -> Iterator[_Site]:
    """Every place one planted change can go, restricted to ``names`` if given."""

    def in_scope(stack: tuple[str, ...]) -> bool:
        return names is None or any(name in names for name in stack)

    def visit(node: ast.AST, stack: tuple[str, ...]) -> Iterator[_Site]:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            stack = (*stack, node.name)
        elif isinstance(node, ast.Assign | ast.AnnAssign) and not stack:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            stack = (*stack, *(t.id for t in targets if isinstance(t, ast.Name)))

        if in_scope(stack):
            yield from _sites_at(node)
        for child in ast.iter_child_nodes(node):
            yield from visit(child, stack)

    yield from visit(tree, ())


def _setter(node: ast.AST, attribute: str, value: object) -> Callable[[], None]:
    return lambda: setattr(node, attribute, value)


def _item_setter(items: list[ast.cmpop], index: int, value: ast.cmpop) -> Callable[[], None]:
    return lambda: items.__setitem__(index, value)


def _sites_at(node: ast.AST) -> Iterator[_Site]:
    line = getattr(node, "lineno", 0)

    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        original = node.value
        changed: int | float = (
            original + 1 if isinstance(original, int) else (original * 1.5 or 1.0)
        )
        yield _Site(
            "constant",
            node,
            line,
            f"constant {original!r} becomes {changed!r}",
            _setter(node, "value", changed),
            _setter(node, "value", original),
        )

    elif isinstance(node, ast.If | ast.IfExp):
        original_test = node.test

        def negate(n: ast.If | ast.IfExp = node) -> None:
            n.test = ast.copy_location(
                ast.UnaryOp(op=ast.Not(), operand=original_test), original_test
            )

        def restore(n: ast.If | ast.IfExp = node) -> None:
            n.test = original_test

        yield _Site(
            "branch", node, line, "condition is negated, so the other branch runs", negate, restore
        )

    elif isinstance(node, ast.BoolOp):
        original_op = node.op
        swapped = ast.Or() if isinstance(original_op, ast.And) else ast.And()
        word = "and" if isinstance(original_op, ast.And) else "or"
        other = "or" if word == "and" else "and"
        yield _Site(
            "branch",
            node,
            line,
            f"'{word}' becomes '{other}'",
            _setter(node, "op", swapped),
            _setter(node, "op", original_op),
        )

    elif isinstance(node, ast.Compare):
        for index, op in enumerate(node.ops):
            replacement = _BOUNDARY_SWAPS.get(type(op))
            if replacement is None:
                continue
            ops = node.ops
            yield _Site(
                "boundary",
                node,
                line,
                f"'{_OP_TEXT[type(op)]}' becomes '{_OP_TEXT[replacement]}'",
                _item_setter(ops, index, replacement()),
                _item_setter(ops, index, op),
            )


def generate_mutants(
    source: str,
    *,
    kinds: Sequence[str] = KINDS,
    names: Sequence[str] | None = None,
) -> list[Mutant]:
    """All single-change mutants of ``source`` of the requested kinds.

    ``names`` limits planting to code inside functions or classes of those names,
    or to module-level assignments of those names (the threshold constants).
    """

    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        msg = f"unknown mutation kind {unknown}; choose from {list(KINDS)}"
        raise ValueError(msg)
    tree = ast.parse(source)
    mutants: list[Mutant] = []
    for site in _collect_sites(tree, None if names is None else frozenset(names)):
        if site.kind not in kinds:
            continue
        site.apply()
        try:
            mutated = ast.unparse(ast.fix_missing_locations(tree))
        finally:
            site.revert()
        compile(mutated, "<mutant>", "exec")
        mutants.append(Mutant(site.kind, site.line, site.description, mutated))
    return mutants


# --- running them -----------------------------------------------------------------


def _run_tests(
    package_dir: Path,
    tests: Sequence[str],
    *,
    timeout: float,
    cwd: Path,
) -> tuple[bool, str]:
    """Run the tests against ``package_dir``'s parent first on the path.

    Returns (tests_passed, how). A hang counts as a failed run: a mutant that
    loops forever was noticed, just by the clock instead of an assertion.
    """

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(package_dir.parent), *filter(None, [env.get("PYTHONPATH")])]
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests]
    try:
        done = subprocess.run(
            command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return done.returncode == 0, "tests passed" if done.returncode == 0 else "tests failed"


def run_mutation_check(
    target: str | Path,
    *,
    tests: Sequence[str] = ("tests",),
    kinds: Sequence[str] = KINDS,
    names: Sequence[str] | None = None,
    timeout: float = 300.0,
    workers: int = 4,
    min_score: float = 1.0,
    cwd: str | Path | None = None,
) -> MutationReport:
    """Plant the mutants in ``target`` (a module file inside a package) and run ``tests``.

    ``tests`` are pytest arguments, run from ``cwd`` (default: the current
    directory). The unmodified package must pass them first, otherwise a red run
    would be read as every mutant being caught.
    """

    target_path = Path(target).resolve()
    if not target_path.is_file() or target_path.suffix != ".py":
        msg = f"mutation target must be an existing .py file, got {str(target)!r}"
        raise ValueError(msg)
    if not 0.0 < min_score <= 1.0:
        msg = f"min_score must be in (0, 1], got {min_score}"
        raise ValueError(msg)
    if importlib.util.find_spec("pytest") is None:
        msg = "mutation-check needs pytest, which is not installed: pip install pytest"
        raise ValueError(msg)
    package_dir = target_path.parent
    run_cwd = Path(cwd) if cwd is not None else Path.cwd()

    mutants = generate_mutants(target_path.read_text(encoding="utf-8"), kinds=kinds, names=names)

    with tempfile.TemporaryDirectory(prefix="trialgate-mutation-") as scratch:

        def stage(label: str, source: str | None) -> Path:
            copy = Path(scratch) / label / package_dir.name
            shutil.copytree(package_dir, copy, ignore=shutil.ignore_patterns("__pycache__"))
            if source is not None:
                (copy / target_path.name).write_text(source, encoding="utf-8")
            return copy

        # Mutants are written through ast.unparse, so the control must be too:
        # otherwise a formatting-only difference could be the thing "caught".
        original = target_path.read_text(encoding="utf-8")
        control_source = ast.unparse(ast.parse(original))
        control = stage("control", control_source)
        passed, how = _run_tests(control, tests, timeout=timeout, cwd=run_cwd)
        if not passed:
            msg = (
                f"the tests do not pass on the unmodified {target_path.name} ({how}); "
                "fix that first, or every mutant would look caught"
            )
            raise ValueError(msg)

        def one(item: tuple[int, Mutant]) -> MutantResult:
            index, mutant = item
            copy = stage(f"m{index}", mutant.source)
            tests_passed, how = _run_tests(copy, tests, timeout=timeout, cwd=run_cwd)
            shutil.rmtree(copy.parent, ignore_errors=True)
            return MutantResult(mutant, caught=not tests_passed, how=how)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = tuple(pool.map(one, enumerate(mutants)))

    return MutationReport(
        target=_display(target_path),
        results=results,
        min_score=min_score,
        kinds=tuple(kinds),
    )


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd())).replace("\\", "/")
    except ValueError:
        return str(path)
