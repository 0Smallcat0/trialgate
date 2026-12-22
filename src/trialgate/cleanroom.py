"""The two-room check: a rebuild made from SPEC.md alone, judged against the original.

Clean-room reimplementation splits the work across a wall. Room A reads the
original and writes down what it does (``SPEC.md``: behaviour, inputs, outputs,
edge cases, no code). Room B gets that file and nothing else and builds its own
version. trialgate cannot be either room -- it has no model to call and no
network -- but it can be the two things the rooms need around them:

- the wall: ``wall_check`` reports anything in room B that came from the
  original (a verbatim run of lines, or an import of the original package);
- the oracle: ``differential_check`` runs the original and the rebuild on the
  same inputs, concentrated on each threshold and one step either side of it,
  and reports every input where their verdicts differ.

That is the same job a gate does for a strategy, done to a gate: if a rebuild
that only knew the spec agrees with the original everywhere, the spec is
complete and the original does what it says; if it does not, the first
disagreement names the input where the spec or one of the two is wrong.

    trialgate cleanroom-check room_b/rebuilt_gates.py --room room_b

The covered function is ``evaluate_gates`` (the threshold verdict of gates 2, 3,
4 and 7); its spec is ``docs/cleanroom/SPEC.md``. The oracle is only as sharp as
its inputs, so run ``trialgate mutation-check`` on the rebuild's own tests too.
"""

from __future__ import annotations

import importlib.util
import itertools
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trialgate.gates import evaluate_gates

_STEP = 1e-6
_MIN_LINE = 20  # shorter lines (a bare "return", a closing bracket) prove nothing
_RUN = 3  # consecutive substantial lines that count as copied


@dataclass(frozen=True, slots=True)
class Disagreement:
    case: dict[str, Any]
    original: str
    rebuilt: str


@dataclass(frozen=True, slots=True)
class Leak:
    file: str
    line: int
    why: str


@dataclass(frozen=True, slots=True)
class CleanRoomReport:
    cases: int
    disagreements: tuple[Disagreement, ...]
    leaks: tuple[Leak, ...]

    @property
    def passed(self) -> bool:
        return not self.disagreements and not self.leaks

    def summary(self) -> str:
        lines = []
        if self.leaks:
            lines.append(f"FAIL  wall: {len(self.leaks)} place(s) in room B came from the original")
            lines.extend(f"        {leak.file}:{leak.line}  {leak.why}" for leak in self.leaks[:10])
        else:
            lines.append("OK    wall: nothing in room B was taken from the original")
        if self.disagreements:
            lines.append(
                f"FAIL  oracle: the rebuild disagrees with the original on "
                f"{len(self.disagreements)} of {self.cases} inputs"
            )
            for item in self.disagreements[:5]:
                lines.append(
                    f"        {item.case}\n          original: {item.original}\n"
                    f"          rebuilt:  {item.rebuilt}"
                )
        else:
            lines.append(
                f"OK    oracle: the rebuild agrees with the original on all {self.cases} inputs"
            )
        lines.append("CLEAN ROOM HOLDS" if self.passed else "CLEAN ROOM BROKEN")
        return "\n".join(lines)


# --- the oracle -----------------------------------------------------------------------


def _around(threshold: float, lo: float, hi: float) -> list[float]:
    return sorted({lo, threshold - _STEP, threshold, threshold + _STEP, hi})


def boundary_cases() -> list[dict[str, Any]]:
    """Inputs at each threshold and one step either side, for default and custom thresholds."""

    cases: list[dict[str, Any]] = []
    for limits in (
        {},
        {"min_observations": 250, "max_pbo": 0.10, "min_dsr": 0.85, "max_stop_breach": 0.20},
    ):
        floor = limits.get("min_observations", 1000)
        pbo_limit = limits.get("max_pbo", 0.05)
        dsr_limit = limits.get("min_dsr", 0.95)
        stop_limit = limits.get("max_stop_breach", 0.10)
        grid = itertools.product(
            sorted({0, floor - 1, floor, floor + 1, 5000}),
            _around(pbo_limit, 0.0, 1.0),
            _around(dsr_limit, 0.0, 1.0),
            [None, *_around(stop_limit, 0.0, 1.0)],
        )
        for observations, pbo, dsr, stop in grid:
            cases.append(
                {
                    "observations": observations,
                    "pbo": pbo,
                    "deflated_sharpe": dsr,
                    "stop_breach": stop,
                    **limits,
                }
            )
    return cases


def _verdict(report: Any) -> str:
    rows = [
        (c.gate, bool(c.passed), float(c.observed), float(c.threshold), c.comparison)
        for c in report.checks
    ]
    return f"passed={bool(report.passed)} checks={rows}"


def load_function(path: str | Path, name: str = "evaluate_gates") -> Callable[..., Any]:
    """Import ``name`` from a file, without putting that file's folder on the path."""

    file = Path(path).resolve()
    if not file.is_file():
        msg = f"no rebuilt module at {str(path)!r}"
        raise ValueError(msg)
    spec = importlib.util.spec_from_file_location(f"_cleanroom_{file.stem}", file)
    if spec is None or spec.loader is None:
        msg = f"cannot load {str(path)!r} as a Python module"
        raise ValueError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    function = getattr(module, name, None)
    if not callable(function):
        msg = f"{str(path)!r} defines no function named {name!r}"
        raise ValueError(msg)
    return function  # type: ignore[no-any-return]


def differential_check(
    rebuilt: Callable[..., Any],
    *,
    original: Callable[..., Any] = evaluate_gates,
    cases: Sequence[dict[str, Any]] | None = None,
) -> tuple[int, tuple[Disagreement, ...]]:
    """Run both on every case. A different verdict or number, or a raise, is a disagreement."""

    pool = list(boundary_cases() if cases is None else cases)
    found: list[Disagreement] = []
    for case in pool:
        expected = _verdict(original(**case))
        try:
            actual = _verdict(rebuilt(**case))
        except Exception as exc:  # the rebuild is untrusted input
            actual = f"raised {type(exc).__name__}: {exc}"
        if actual != expected:
            found.append(Disagreement(case, expected, actual))
    return len(pool), tuple(found)


# --- the wall -------------------------------------------------------------------------


def _substantial(text: str) -> list[tuple[int, str]]:
    out = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = re.sub(r"\s+", " ", raw.strip())
        if len(line) >= _MIN_LINE and not line.startswith(("#", "//")):
            out.append((number, line))
    return out


def wall_check(room: str | Path, originals: Sequence[str | Path]) -> tuple[Leak, ...]:
    """Everything in ``room`` that is not independent of ``originals``.

    Flags a Python file that imports the original package, and any file (SPEC.md
    included) holding a run of ``_RUN`` consecutive substantial lines that also
    appear, in that order, in an original source file.
    """

    shingles: set[tuple[str, ...]] = set()
    for original in originals:
        lines = [line for _, line in _substantial(Path(original).read_text(encoding="utf-8"))]
        shingles.update(tuple(lines[i : i + _RUN]) for i in range(len(lines) - _RUN + 1))

    leaks: list[Leak] = []
    root = Path(room)
    for file in sorted(path for path in root.rglob("*") if path.is_file()):
        if file.suffix not in {".py", ".md", ".txt"} or "__pycache__" in file.parts:
            continue
        text = file.read_text(encoding="utf-8", errors="replace")
        shown = str(file.relative_to(root)).replace("\\", "/")
        if file.suffix == ".py":
            for number, raw in enumerate(text.splitlines(), start=1):
                if re.match(r"\s*(import|from)\s+trialgate\b", raw):
                    leaks.append(Leak(shown, number, "imports the original package"))
        rows = _substantial(text)
        for i in range(len(rows) - _RUN + 1):
            if tuple(line for _, line in rows[i : i + _RUN]) in shingles:
                leaks.append(Leak(shown, rows[i][0], f"{_RUN} lines identical to the original"))
    return tuple(leaks)


def run_cleanroom_check(
    rebuilt_path: str | Path,
    *,
    function: str = "evaluate_gates",
    room: str | Path | None = None,
    originals: Sequence[str | Path] | None = None,
) -> CleanRoomReport:
    """Wall check on ``room`` (default: the rebuild's folder), then the oracle."""

    sources = (
        list(originals)
        if originals is not None
        else sorted(Path(__file__).resolve().parent.glob("*.py"))
    )
    leaks = wall_check(room if room is not None else Path(rebuilt_path).resolve().parent, sources)
    cases, disagreements = differential_check(load_function(rebuilt_path, function))
    return CleanRoomReport(cases, disagreements, leaks)
