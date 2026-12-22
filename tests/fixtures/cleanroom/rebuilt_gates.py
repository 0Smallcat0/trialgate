"""Room B's build of docs/cleanroom/SPEC.md: written from the spec, not from gates.py."""

from __future__ import annotations

import operator
from types import SimpleNamespace


def evaluate_gates(
    *,
    observations,
    pbo,
    deflated_sharpe,
    stop_breach=None,
    min_observations=1000,
    max_pbo=0.05,
    min_dsr=0.95,
    max_stop_breach=0.10,
):
    rows = [
        ("data floor (gate 2)", observations, min_observations, ">="),
        ("PBO (gate 3)", pbo, max_pbo, "<="),
        ("DSR (gate 4)", deflated_sharpe, min_dsr, ">="),
    ]
    if stop_breach is not None:
        rows.append(("stop-line survivability (gate 7)", stop_breach, max_stop_breach, "<="))
    tests = {">=": operator.ge, "<=": operator.le}
    checks = [
        SimpleNamespace(
            gate=name,
            passed=tests[direction](value, limit),
            observed=float(value),
            threshold=float(limit),
            comparison=direction,
        )
        for name, value, limit, direction in rows
    ]
    return SimpleNamespace(checks=checks, passed=all(c.passed for c in checks))
