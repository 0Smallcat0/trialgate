"""Pin the gates' own thresholds, boundaries and gate-9 arithmetic.

``trialgate mutation-check`` found these gaps in gates.py: a wrong default
threshold, a comparison shifted by one step and a wrong stress constant each
left every earlier test green. Each test below kills one of those planted
mutants (see tests/test_mutation.py for the check itself).
"""

from __future__ import annotations

import random
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trialgate import (
    GateCheck,
    append_trial,
    deflated_sharpe_ratio,
    evaluate_gates,
    evaluate_registry,
    load_period_costs,
    performance_matrix,
    sharpe_ratio,
)
from trialgate.gates import _declares_positive_cost

_NOW = datetime(2026, 10, 21, 12, 0, tzinfo=UTC)
_START = datetime(2019, 1, 1, tzinfo=UTC)
_END = datetime(2025, 6, 30, tzinfo=UTC)


def _register(path: Path, returns: list[float], costs: list[float] | None, label: str) -> int:
    return append_trial(
        path,
        recorded_at=_NOW,
        code_version="test",
        strategy_id="drift",
        parameters={"label": label},
        universe=("SYNTH",),
        data_start=_START,
        data_end=_END,
        cost_assumptions={"round_trip_bps": "10"},
        metrics={},
        operator_note=label,
        period_returns=returns,
        period_costs=costs,
    ).trial_id


def _edge_registry(path: Path, *, periods: int = 600, cost: float = 0.0005) -> int:
    """A candidate with a real edge net of ``cost``, plus four noise trials."""

    rng = random.Random(3)
    costs = [cost] * periods
    gross = [rng.gauss(0.002, 0.01) for _ in range(periods)]
    candidate = _register(path, [g - c for g, c in zip(gross, costs, strict=True)], costs, "edge")
    for other in range(4):
        _register(
            path, [rng.gauss(0.0, 0.01) for _ in range(periods)], [cost] * periods, f"n{other}"
        )
    return candidate


def _gate9(path: Path, candidate: int, **kwargs: object):  # type: ignore[no-untyped-def]
    report = evaluate_registry(
        path,
        candidate_trial_id=candidate,
        periods_per_year=252,
        effective_trials=5,
        block_count=8,
        min_observations=100,
        **kwargs,  # type: ignore[arg-type]
    )
    return next(check for check in report.checks if check.gate == "cost stress (gate 9)")


# --- default thresholds are the documented ones ----------------------------------


def test_default_pbo_ceiling_is_five_percent() -> None:
    assert evaluate_gates(observations=2000, pbo=0.05, deflated_sharpe=0.99).passed
    assert not evaluate_gates(observations=2000, pbo=0.0501, deflated_sharpe=0.99).passed


def test_default_stop_breach_ceiling_is_ten_percent_and_inclusive() -> None:
    assert evaluate_gates(observations=2000, pbo=0.0, deflated_sharpe=0.99, stop_breach=0.10).passed
    assert not evaluate_gates(
        observations=2000, pbo=0.0, deflated_sharpe=0.99, stop_breach=0.1001
    ).passed


def test_a_passing_data_floor_carries_no_shortfall_note() -> None:
    at_floor = evaluate_gates(observations=1000, pbo=0.0, deflated_sharpe=0.99).checks[0]
    one_short = evaluate_gates(observations=999, pbo=0.0, deflated_sharpe=0.99).checks[0]

    assert at_floor.passed and at_floor.detail == ""
    assert not one_short.passed and one_short.detail == "1 more observations needed"


def test_shortfall_blames_zero_periods_only_when_there_were_some(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    rng = random.Random(5)
    for label in ("a", "b", "c"):
        _register(registry, [rng.gauss(0.001, 0.01) for _ in range(40)], None, label)

    floor = evaluate_registry(
        registry,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=3,
        block_count=4,
        min_observations=50,
        require_declared_costs=False,
        cost_multiplier=None,
    ).checks[0]

    # 40 of 40 periods had a return: the plain shortfall, not the "flat days" one.
    assert floor.detail == "10 more observations needed"


# --- gate 9's arithmetic -----------------------------------------------------------


def test_gate_9_defaults_to_charging_the_costs_twice(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    candidate = _edge_registry(registry)

    default = _gate9(registry, candidate)
    explicit = _gate9(registry, candidate, cost_multiplier=2.0)

    assert default.detail.startswith("at 2x the costs")
    assert default.observed == explicit.observed


def test_gate_9_stressed_dsr_is_the_returns_minus_the_extra_charge(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    candidate = _edge_registry(registry)
    matrix = performance_matrix(registry)
    returns = [row[0] for row in matrix]
    costs = load_period_costs(registry, candidate)
    assert costs is not None
    sharpes = [
        sharpe_ratio([row[column] for row in matrix], periods_per_year=252)
        for column in range(len(matrix[0]))
    ]

    for multiplier in (1.5, 3.0):
        stressed = [r - (multiplier - 1.0) * c for r, c in zip(returns, costs, strict=True)]
        expected = deflated_sharpe_ratio(
            stressed, trial_sharpes=sharpes, periods_per_year=252, effective_trials=5
        ).deflated_sharpe_ratio

        assert _gate9(registry, candidate, cost_multiplier=multiplier).observed == expected


def test_gate_9_reports_the_cost_multiple_where_the_mean_return_reaches_zero(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "registry.jsonl"
    candidate = _edge_registry(registry)
    returns = [row[0] for row in performance_matrix(registry)]
    costs = load_period_costs(registry, candidate)
    assert costs is not None
    breakeven = 1.0 + sum(returns) / sum(costs)

    assert f"reaches zero at {breakeven:.2f}x those costs" in _gate9(registry, candidate).detail


def test_gate_9_names_a_mean_return_of_exactly_zero_as_already_gone(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    flat = [0.01, -0.01] * 300  # sums to exactly 0.0
    candidate = _register(registry, flat, [0.0005] * 600, "flat")
    rng = random.Random(9)
    for other in range(3):
        _register(registry, [rng.gauss(0.0, 0.01) for _ in range(600)], [0.0005] * 600, f"n{other}")

    assert "already at or below zero" in _gate9(registry, candidate).detail


def test_gate_9_passes_a_dsr_exactly_at_the_threshold(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    candidate = _edge_registry(registry)
    observed = _gate9(registry, candidate).observed

    at_threshold = _gate9(registry, candidate, min_dsr=observed)
    just_above = _gate9(registry, candidate, min_dsr=observed + 1e-9)

    assert at_threshold.passed
    assert not just_above.passed


def test_gate_9_reports_a_breakeven_only_just_above_one_as_a_multiple(tmp_path: Path) -> None:
    """Mean return 20% of the costs: it dies at 1.2x, and the report says so."""

    registry = tmp_path / "registry.jsonl"
    candidate = _edge_registry(registry, cost=0.00102)
    returns = [row[0] for row in performance_matrix(registry)]
    costs = load_period_costs(registry, candidate)
    assert costs is not None
    breakeven = 1.0 + sum(returns) / sum(costs)
    assert 1.0 < breakeven < 1.5, "the fixture must land where the two phrasings differ"

    detail = _gate9(registry, candidate).detail

    assert f"reaches zero at {breakeven:.2f}x those costs" in detail
    assert "already" not in detail


# --- the report's wording carries the verdict ----------------------------------------


def test_describe_leads_with_the_verdict_and_appends_a_detail_only_when_there_is_one() -> None:
    plain = GateCheck("PBO (gate 3)", True, 0.02, 0.05, "<=")
    failing = GateCheck("DSR (gate 4)", False, 0.6, 0.95, ">=", detail="too lucky")

    assert plain.describe() == "PASS  PBO (gate 3): 0.02 (needs <= 0.05)"
    assert failing.describe() == "FAIL  DSR (gate 4): 0.6 (needs >= 0.95)  -- too lucky"


def test_a_declared_cost_below_one_unit_still_counts_as_declared() -> None:
    assert _declares_positive_cost({"round_trip_bps": "0.5"})
    assert not _declares_positive_cost({"round_trip_bps": "0"})
    assert not _declares_positive_cost({})


def _small_registry(
    path: Path, trials: int, *, strategy: str = "drift", declared: bool = True
) -> None:
    rng = random.Random(1)
    for index in range(trials):
        append_trial(
            path,
            recorded_at=_NOW,
            code_version="test",
            strategy_id=strategy,
            parameters={"i": str(index)},
            universe=("SYNTH",),
            data_start=_START,
            data_end=_END,
            cost_assumptions={"round_trip_bps": "10" if declared else "0"},
            metrics={},
            operator_note=str(index),
            period_returns=[rng.gauss(0.001, 0.01) for _ in range(60)],
        )


def _judge(path: Path, **kwargs: object):  # type: ignore[no-untyped-def]
    return evaluate_registry(
        path,
        candidate_trial_id=kwargs.pop("candidate_trial_id", 1),  # type: ignore[arg-type]
        periods_per_year=252,
        effective_trials=3,
        block_count=4,
        min_observations=10,
        cost_multiplier=None,
        **kwargs,  # type: ignore[arg-type]
    )


def test_an_unknown_trial_lists_at_most_ten_registered_ids(tmp_path: Path) -> None:
    ten = tmp_path / "ten.jsonl"
    eleven = tmp_path / "eleven.jsonl"
    _small_registry(ten, 10)
    _small_registry(eleven, 11)

    with pytest.raises(ValueError, match=r"ids are \[1, 2, 3, 4, 5, 6, 7, 8, 9, 10\]$"):
        _judge(ten, candidate_trial_id=99)
    with pytest.raises(ValueError, match=r"ids are \[1, 2, 3, 4, 5, 6, 7, 8, 9, 10\]\.\.\.$"):
        _judge(eleven, candidate_trial_id=99)


def test_an_unknown_trial_names_the_strategy_it_was_looked_up_under(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    _small_registry(registry, 3)

    with pytest.raises(ValueError, match="trial 99 is not registered under strategy_id 'drift'"):
        _judge(registry, candidate_trial_id=99, strategy_id="drift")
    with pytest.raises(ValueError) as plain:
        _judge(registry, candidate_trial_id=99)
    assert "strategy_id" not in str(plain.value)


def test_undeclared_costs_name_at_most_five_trials(tmp_path: Path) -> None:
    five = tmp_path / "five.jsonl"
    six = tmp_path / "six.jsonl"
    _small_registry(five, 5, declared=False)
    _small_registry(six, 6, declared=False)

    def detail(path: Path) -> str:
        return next(c for c in _judge(path).checks if c.gate == "declared costs (gate 8)").detail

    assert detail(five).endswith("left it out of their returns: 1, 2, 3, 4, 5")
    assert detail(six).endswith("left it out of their returns: 1, 2, 3, 4, 5...")


@pytest.mark.parametrize("name", ["pbo", "deflated_sharpe", "stop_breach"])
def test_a_probability_outside_zero_to_one_is_refused(name: str) -> None:
    inputs = {"observations": 2000, "pbo": 0.01, "deflated_sharpe": 0.99, "stop_breach": 0.01}
    for edge in (0.0, 1.0):
        evaluate_gates(**{**inputs, name: edge})  # type: ignore[arg-type]
    for outside in (-1e-9, 1.0 + 1e-9):
        with pytest.raises(ValueError, match="probabilities"):
            evaluate_gates(**{**inputs, name: outside})  # type: ignore[arg-type]
