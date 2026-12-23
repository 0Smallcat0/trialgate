"""The mutation check has to be checked too: known answers in, known verdicts out.

A mutation check that reports "all caught" because it never really ran the
mutants is the same blind spot it exists to find. So these tests feed it a
tiny gate with a strong suite (must catch all three kinds) and a weak one
(must name the survivors), and run it once on the real gates.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from trialgate.__main__ import main
from trialgate.mutation import KINDS, generate_mutants, run_mutation_check

GUARD = """\
THRESHOLD = 10


def gate(value):
    if value >= THRESHOLD and value < 1000:
        return True
    return False
"""

STRONG = """\
from miniguard.guard import gate


def test_gate():
    assert gate(10) is True
    assert gate(9) is False
    assert gate(999) is True
    assert gate(1000) is False
    assert gate(500) is True
    assert gate(11) is True
"""

WEAK = """\
from miniguard.guard import gate


def test_gate():
    assert gate(500) is True
    assert gate(0) is False
"""

HALF = WEAK + "    assert gate(10) is True" + chr(10)

ROOT = Path(__file__).resolve().parents[1]


def _project(tmp_path: Path, suite: str) -> Path:
    package = tmp_path / "src" / "miniguard"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "guard.py").write_text(GUARD, encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_guard.py").write_text(suite, encoding="utf-8")
    return package / "guard.py"


def test_generate_plants_one_change_per_mutant_in_each_kind() -> None:
    mutants = generate_mutants(GUARD)

    by_kind = {kind: [m for m in mutants if m.kind == kind] for kind in KINDS}
    assert {m.description for m in by_kind["constant"]} == {
        "constant 10 becomes 11",
        "constant 1000 becomes 1001",
    }
    assert {m.description for m in by_kind["boundary"]} == {
        "'>=' becomes '>'",
        "'<' becomes '<='",
    }
    assert {m.description for m in by_kind["branch"]} == {
        "condition is negated, so the other branch runs",
        "'and' becomes 'or'",
    }
    original = {line for line in GUARD.splitlines() if line.strip()}
    for mutant in mutants:
        compile(mutant.source, "<mutant>", "exec")
        changed = {line for line in mutant.source.splitlines() if line.strip()} ^ original
        assert changed, "a mutant identical to the original would be an unbeatable survivor"


def test_name_filter_limits_where_changes_are_planted() -> None:
    only_threshold = generate_mutants(GUARD, names=["THRESHOLD"])

    assert [m.description for m in only_threshold] == ["constant 10 becomes 11"]


def test_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown mutation kind"):
        generate_mutants(GUARD, kinds=["typo"])


def test_a_strong_suite_catches_all_three_kinds(tmp_path: Path) -> None:
    target = _project(tmp_path, STRONG)

    report = run_mutation_check(target, tests=["tests"], cwd=tmp_path)

    assert report.passed
    assert [report.score(kind) for kind in KINDS] == [1.0, 1.0, 1.0]
    assert report.summary().endswith("ALL THREE KINDS CAUGHT")


def test_a_weak_suite_is_told_exactly_which_changes_it_missed(tmp_path: Path) -> None:
    target = _project(tmp_path, WEAK)

    report = run_mutation_check(target, tests=["tests"], cwd=tmp_path)

    survivors = {r.mutant.description for r in report.results if not r.caught}
    assert survivors == {
        "constant 10 becomes 11",
        "constant 1000 becomes 1001",
        "'>=' becomes '>'",
        "'<' becomes '<='",
    }
    assert not report.passed
    assert "SURVIVED" in report.summary()
    assert report.summary().endswith("TESTS MISSED A PLANTED WRONG GATE")


def test_min_score_accepts_a_partial_catch_rate(tmp_path: Path) -> None:
    target = _project(tmp_path, HALF)  # catches one of each constant and boundary, both branches

    assert run_mutation_check(target, tests=["tests"], cwd=tmp_path, min_score=0.5).passed
    assert not run_mutation_check(target, tests=["tests"], cwd=tmp_path, min_score=0.6).passed


def test_a_kind_with_nowhere_to_plant_does_not_count_as_caught(tmp_path: Path) -> None:
    target = _project(tmp_path, STRONG)

    report = run_mutation_check(target, tests=["tests"], names=["THRESHOLD"], cwd=tmp_path)

    assert not report.passed
    assert "NONE  branch" in report.summary()


def test_a_red_baseline_is_refused_not_read_as_everything_caught(tmp_path: Path) -> None:
    target = _project(tmp_path, STRONG.replace("gate(10) is True", "gate(10) is False"))

    with pytest.raises(ValueError, match="do not pass on the unmodified"):
        run_mutation_check(target, tests=["tests"], cwd=tmp_path)


def test_a_missing_pytest_is_named_not_blamed_on_the_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _project(tmp_path, STRONG)
    monkeypatch.setattr("importlib.util.find_spec", lambda name, package=None: None)

    with pytest.raises(ValueError, match="needs pytest, which is not installed"):
        run_mutation_check(target, tests=["tests"], cwd=tmp_path)


def test_cli_exit_status_follows_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    strong = _project(tmp_path, STRONG)
    monkeypatch.chdir(tmp_path)

    assert main(["mutation-check", str(strong), "--tests", "tests"]) == 0
    assert "ALL THREE KINDS CAUGHT" in capsys.readouterr().out

    (tmp_path / "tests" / "test_guard.py").write_text(WEAK, encoding="utf-8")
    assert main(["mutation-check", str(strong), "--tests", "tests"]) == 1
    assert "SURVIVED" in capsys.readouterr().err

    assert main(["mutation-check", str(tmp_path / "missing.py")]) == 1


def test_the_real_gate_thresholds_are_pinned_against_all_three_kinds() -> None:
    """The check run on trialgate's own gates.py, narrowed to stay fast."""

    report = run_mutation_check(
        ROOT / "src" / "trialgate" / "gates.py",
        tests=["tests/test_gates.py", "tests/test_gate_boundaries.py"],
        names=["_checks", "_stop_check", "DEFAULT_MAX_PBO", "DEFAULT_MAX_STOP_BREACH"],
        cwd=ROOT,
        workers=4,
    )

    survivors = [(r.mutant.line, r.mutant.description) for r in report.results if not r.caught]
    assert survivors == []
    assert all(report.of_kind(kind) for kind in KINDS)
