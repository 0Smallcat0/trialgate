"""The one-call path a stranger takes: register trials, then ask for a verdict."""

from __future__ import annotations

import random
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trialgate import (
    GateReport,
    ValidationInputError,
    append_trial,
    evaluate_registry,
    load_trials,
    performance_matrix,
    sharpe_ratio,
)

_NOW = datetime(2026, 7, 2, 12, 0, tzinfo=UTC)
_START = datetime(2019, 1, 1, tzinfo=UTC)
_END = datetime(2025, 6, 30, tzinfo=UTC)


def _register_noise_sweep(
    path: Path,
    configs: int = 12,
    periods: int = 300,
    round_trip_bps: str = "25",
    cost_flags: dict[str, str] | None = None,
) -> None:
    """A random walk filtered by N different lookbacks: no edge exists."""

    rng = random.Random(11)
    prices = [100.0]
    for _ in range(periods):
        prices.append(prices[-1] * (1.0 + rng.gauss(0.0, 0.012)))
    raw = [prices[index + 1] / prices[index] - 1.0 for index in range(periods)]

    for config in range(configs):
        lookback = 2 + config
        returns = [
            raw[day] if day >= lookback and prices[day] - prices[day - lookback] > 0 else 0.0
            for day in range(periods)
        ]
        append_trial(
            path,
            recorded_at=_NOW,
            code_version="test",
            strategy_id="noise",
            parameters={"lookback": str(lookback)},
            universe=("SYNTH",),
            data_start=_START,
            data_end=_END,
            cost_assumptions={"round_trip_bps": round_trip_bps, **(cost_flags or {})},
            metrics={},
            operator_note=f"config {config}",
            period_returns=returns,
        )


def test_a_noise_sweep_is_not_qualified(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path)
    trials = load_trials(registry_path)

    report = evaluate_registry(
        registry_path,
        candidate_trial_id=trials[-1].trial_id,
        periods_per_year=252,
        effective_trials=len(trials),
        block_count=8,
        min_observations=100,
    )

    assert not report.passed
    assert [check.gate for check in report.checks] == [
        "data floor (gate 2)",
        "PBO (gate 3)",
        "DSR (gate 4)",
        "declared costs (gate 8)",
        "cost stress (gate 9)",
    ]
    assert "NOT QUALIFIED" in report.summary()


def test_a_gross_of_cost_registry_fails_the_cost_gate(tmp_path: Path) -> None:
    """Returns that were never charged for execution are not returns."""

    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, configs=4, round_trip_bps="0")

    report = evaluate_registry(
        registry_path,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=4,
        block_count=4,
        min_observations=100,
    )
    costs = next(check for check in report.checks if check.gate.startswith("declared costs"))

    assert not costs.passed
    assert costs.observed == 0.0
    assert costs.threshold == 4.0
    assert "priced execution at zero" in costs.detail


@pytest.mark.parametrize(
    "flags",
    [{"deducted": "false"}, {"Charged": "No"}, {"net_of_costs": "0"}],
)
def test_a_cost_declared_but_not_charged_fails_the_cost_gate(
    tmp_path: Path, flags: dict[str, str]
) -> None:
    """Naming the price of execution is not paying it."""

    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, configs=4, round_trip_bps="58.5", cost_flags=flags)

    report = evaluate_registry(
        registry_path,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=4,
        block_count=4,
        min_observations=100,
    )
    costs = next(check for check in report.checks if check.gate.startswith("declared costs"))

    assert not costs.passed
    assert costs.observed == 0.0
    assert "left it out of their returns" in costs.detail


def test_a_charged_flag_is_an_answer_not_a_price(tmp_path: Path) -> None:
    def cost_gate(round_trip_bps: str, flags: dict[str, str]) -> bool:
        registry_path = tmp_path / f"registry_{round_trip_bps}.jsonl"
        _register_noise_sweep(
            registry_path, configs=4, round_trip_bps=round_trip_bps, cost_flags=flags
        )
        report = evaluate_registry(
            registry_path,
            candidate_trial_id=1,
            periods_per_year=252,
            effective_trials=4,
            block_count=4,
            min_observations=100,
        )
        return next(c for c in report.checks if c.gate.startswith("declared costs")).passed

    assert cost_gate("25", {"deducted": "true"})
    assert not cost_gate("0", {"charged": "1"})


def test_the_cost_gate_can_be_waived_but_not_by_accident(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, configs=4, round_trip_bps="0")

    report = evaluate_registry(
        registry_path,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=4,
        block_count=4,
        min_observations=100,
        require_declared_costs=False,
    )

    assert not any(check.gate.startswith("declared costs") for check in report.checks)


def test_the_stop_line_gate_is_absent_until_a_policy_is_given(tmp_path: Path) -> None:
    """No default stop line: the library measures a policy, it does not invent one."""

    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, configs=4)

    without = evaluate_registry(
        registry_path,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=4,
        block_count=4,
        min_observations=100,
    )
    with_policy = evaluate_registry(
        registry_path,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=4,
        block_count=4,
        min_observations=100,
        stop_loss_fraction=0.15,
    )
    stop = next(
        check for check in with_policy.checks if check.gate.startswith("stop-line survivability")
    )

    assert not any(check.gate.startswith("stop-line") for check in without.checks)
    assert 0.0 <= stop.observed <= 1.0
    assert stop.passed and "annualized volatility" in stop.detail
    # A pass never says how much bigger to bet: the demo's random walk read
    # 「size x7.56」 here.
    assert "size x" not in stop.detail


def test_the_data_floor_counts_periods_with_a_return_not_the_calendar(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, periods=300)
    candidate = performance_matrix(registry_path)
    active = sum(1 for row in candidate if row[0] != 0.0)
    assert 0 < active < 300

    report = evaluate_registry(
        registry_path,
        candidate_trial_id=1,
        periods_per_year=252,
        effective_trials=12,
        block_count=8,
        min_observations=active + 1,
    )
    floor = next(check for check in report.checks if check.gate.startswith("data floor"))

    assert floor.observed == float(active)
    assert not floor.passed
    assert f"only {active} of 300 periods had a return" in floor.detail


def test_an_unregistered_candidate_is_rejected(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, configs=3)

    with pytest.raises(ValueError, match="not registered"):
        evaluate_registry(
            registry_path,
            candidate_trial_id=99,
            periods_per_year=252,
            effective_trials=3,
            block_count=8,
        )


def test_more_assumed_trials_can_only_make_the_verdict_harsher(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path)

    def dsr_for(effective_trials: int) -> float:
        report = evaluate_registry(
            registry_path,
            candidate_trial_id=1,
            periods_per_year=252,
            effective_trials=effective_trials,
            block_count=8,
            min_observations=100,
        )
        return next(check for check in report.checks if check.gate.startswith("DSR")).observed

    assert dsr_for(12) < dsr_for(1)


def test_a_constant_candidate_is_named(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, configs=3)
    append_trial(
        registry_path,
        recorded_at=_NOW,
        code_version="test",
        strategy_id="noise",
        parameters={},
        universe=("SYNTH",),
        data_start=_START,
        data_end=_END,
        cost_assumptions={},
        metrics={},
        operator_note="never traded",
        period_returns=[0.001] * 300,
    )

    with pytest.raises(ValidationInputError, match=r"trial 4 returned 0\.001 in every period"):
        evaluate_registry(
            registry_path,
            candidate_trial_id=4,
            periods_per_year=252,
            effective_trials=4,
            block_count=4,
        )


@pytest.mark.parametrize("periods_per_year", [0, -1])
def test_an_impossible_periods_per_year_is_named(tmp_path: Path, periods_per_year: int) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _register_noise_sweep(registry_path, configs=3)

    with pytest.raises(ValueError, match="periods_per_year must be at least 1"):
        evaluate_registry(
            registry_path,
            candidate_trial_id=1,
            periods_per_year=periods_per_year,
            effective_trials=3,
            block_count=4,
        )
    with pytest.raises(ValueError, match="periods_per_year must be at least 1"):
        sharpe_ratio([0.01, -0.01, 0.02], periods_per_year=periods_per_year)


def test_copies_of_a_trial_never_improve_the_verdict(tmp_path: Path) -> None:
    rng = random.Random(1)
    trials = [[rng.gauss(0.0009, 0.01) for _ in range(400)] for _ in range(10)]
    middling = sorted(trials, key=sum)[5]

    def judge(name: str, columns: list[list[float]]) -> GateReport:
        path = tmp_path / name
        for index, returns in enumerate(columns):
            append_trial(
                path,
                recorded_at=_NOW,
                code_version="test",
                strategy_id="copies",
                parameters={"i": str(index)},
                universe=("SYNTH",),
                data_start=_START,
                data_end=_END,
                cost_assumptions={"round_trip_bps": "5"},
                metrics={},
                operator_note="",
                period_returns=returns,
            )
        best = max(range(10), key=lambda index: sum(columns[index])) + 1
        return evaluate_registry(
            path,
            candidate_trial_id=best,
            periods_per_year=252,
            effective_trials=len(columns),
            cost_multiplier=None,
        )

    alone = {check.gate: check.observed for check in judge("alone", trials).checks}
    copied = {
        check.gate: check.observed for check in judge("copied", trials + [middling] * 10).checks
    }
    pbo, dsr = "PBO (gate 3)", "DSR (gate 4)"
    assert copied[pbo] == alone[pbo]
    assert copied[dsr] < alone[dsr]
