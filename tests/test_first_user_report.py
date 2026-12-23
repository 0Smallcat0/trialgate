"""Failures a first outside user ran into: bad input must be refused by name."""

import importlib.util
import json
import random
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trialgate import (
    TrialRegistryError,
    append_trial,
    evaluate_registry,
    probability_of_backtest_overfitting,
)
from trialgate.mutation import run_mutation_check
from trialgate.registry import verify_chain

NOW = datetime(2024, 1, 1, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[1]


def _series(seed: int) -> list[float]:
    return [random.Random(seed * 100_000 + i).gauss(0.0005, 0.01) for i in range(1200)]


def _add(path: Path, returns: list[float] | None, **extra: object) -> None:
    fields: dict[str, object] = {
        "recorded_at": NOW,
        "code_version": "x",
        "strategy_id": "s",
        "parameters": {},
        "universe": ("B",),
        "data_start": NOW,
        "data_end": NOW,
        "cost_assumptions": {"bps": "1"},
        "metrics": {},
        "operator_note": "",
    }
    fields.update(extra)
    append_trial(path, period_returns=returns, **fields)  # type: ignore[arg-type]


def _evaluate(path: Path, trial: int, periods_per_year: int = 252) -> None:
    evaluate_registry(
        path,
        candidate_trial_id=trial,
        periods_per_year=periods_per_year,
        effective_trials=2,
    )


def test_license_metadata_is_the_spdx_form_setuptools_still_builds() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["license"] == "MIT"
    assert not any(c.startswith("License ::") for c in config["project"]["classifiers"])
    assert config["build-system"]["requires"][0] == "setuptools>=77"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1.5])
def test_an_impossible_return_is_refused_before_it_reaches_the_log(
    tmp_path: Path, bad: float
) -> None:
    registry = tmp_path / "r.jsonl"
    with pytest.raises(TrialRegistryError, match="period_returns must be finite"):
        _add(registry, [0.01, bad, 0.02])
    assert not registry.exists()


def test_losing_everything_is_still_a_return(tmp_path: Path) -> None:
    _add(tmp_path / "r.jsonl", [0.01, -1.0])


def test_the_advice_for_missing_returns_works(tmp_path: Path) -> None:
    registry = tmp_path / "r.jsonl"
    _add(registry, _series(1))
    _add(registry, None, strategy_id="other")
    _add(registry, _series(2))
    with pytest.raises(TrialRegistryError) as refused:
        _evaluate(registry, 1)
    assert "start a new registry and re-run every trial" in str(refused.value)
    assert "pass strategy_id" in str(refused.value)
    # Both pieces of advice, followed.
    evaluate_registry(
        registry,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=2,
        strategy_id="s",
    )
    fresh = tmp_path / "new.jsonl"
    for seed in (1, 2):
        _add(fresh, _series(seed))
    _evaluate(fresh, 1)


@pytest.mark.parametrize("folder", ["r.jsonl.returns", "r.jsonl.costs"])
@pytest.mark.parametrize("damage", ["edited", "deleted", "not text"])
def test_verify_fails_on_a_damaged_series_file(tmp_path: Path, folder: str, damage: str) -> None:
    registry = tmp_path / "r.jsonl"
    for seed in (1, 2):
        _add(registry, _series(seed), period_costs=[0.001] * 1200)
    assert verify_chain(registry).ok
    target = tmp_path / folder / "2.json"
    if damage == "edited":
        target.write_text(json.dumps([1, 2]), encoding="utf-8")
    elif damage == "deleted":
        target.unlink()
    else:
        target.write_bytes(b"\xff\xfe")
    report = verify_chain(registry)
    assert not report.ok
    assert report.problem is not None and "2.json" in report.problem


def test_verify_reports_a_registry_that_is_not_text(tmp_path: Path) -> None:
    registry = tmp_path / "r.jsonl"
    registry.write_bytes(b"\xff\xfe\n")
    report = verify_chain(registry)
    assert not report.ok
    assert report.problem is not None and "not UTF-8" in report.problem


def test_a_constant_candidate_is_named(tmp_path: Path) -> None:
    registry = tmp_path / "r.jsonl"
    _add(registry, [0.001] * 1200)
    _add(registry, _series(2))
    with pytest.raises(ValueError, match="trial 1: .*0.001 in every period"):
        _evaluate(registry, 1)


@pytest.mark.parametrize("periods_per_year", [0, -1])
def test_periods_per_year_below_one_is_named(tmp_path: Path, periods_per_year: int) -> None:
    registry = tmp_path / "r.jsonl"
    for seed in (1, 2):
        _add(registry, _series(seed))
    with pytest.raises(ValueError, match="periods_per_year must be at least 1"):
        _evaluate(registry, 1, periods_per_year)
    _evaluate(registry, 1, periods_per_year=1)


def test_mutation_check_says_pytest_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "gate.py").write_text("LIMIT = 5\n", encoding="utf-8")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ValueError, match="needs pytest"):
        run_mutation_check(package / "gate.py", cwd=tmp_path)


def test_pbo_does_not_depend_on_column_order_when_columns_tie_in_sample() -> None:
    rng = random.Random(3)
    matrix = []
    for i in range(64):
        quiet = (i // 4) % 2 == 0
        first = 0.0 if quiet else rng.gauss(0, 0.01)
        second = 0.0 if quiet else rng.gauss(0, 0.01)
        matrix.append([first, second, -0.01 + rng.gauss(0, 0.001)])
    swapped = [[row[1], row[0], row[2]] for row in matrix]
    assert (
        probability_of_backtest_overfitting(matrix, block_count=16).pbo
        == probability_of_backtest_overfitting(swapped, block_count=16).pbo
    )


@pytest.mark.parametrize("flags", [["-u"], []])
def test_a_reader_that_closes_the_pipe_gets_no_traceback(tmp_path: Path, flags: list[str]) -> None:
    command = [
        sys.executable,
        *flags,
        "-m",
        "trialgate",
        "import-freqtrade",
        str(ROOT / "tests" / "fixtures" / "freqtrade"),
        "--registry",
        str(tmp_path / "r.jsonl"),
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout is not None and process.stderr is not None
        process.stdout.close()
        errors = process.stderr.read()
    assert errors == b""
    assert process.returncode == 1
