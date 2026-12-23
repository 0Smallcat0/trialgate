"""The fast CSCV must agree with the obvious slow one.

``probability_of_backtest_overfitting`` assembles each split's column Sharpes
from per-block sums instead of recomputing them over raw rows. That is an
optimization, not a change of definition, so it is pinned against a direct
transcription of the definition: rebuild the rows, call statistics.stdev.
"""

from __future__ import annotations

import random
import statistics
from fractions import Fraction
from itertools import combinations, permutations

import pytest

from trialgate import probability_of_backtest_overfitting


def _reference_pbo(performance_matrix: list[list[float]], *, block_count: int) -> float:
    """CSCV written the slow, literal way."""

    observations = len(performance_matrix)
    strategies = len(performance_matrix[0])
    usable_rows = observations - (observations % block_count)
    block_size = usable_rows // block_count
    block_slices = [
        performance_matrix[block * block_size : (block + 1) * block_size]
        for block in range(block_count)
    ]

    def column_sharpe(rows: list[list[float]], column: int) -> float:
        values = [row[column] for row in rows]
        if len(values) < 2:
            return 0.0
        stdev = statistics.stdev(values)
        if stdev == 0.0:
            return 0.0
        return statistics.fmean(values) / stdev

    overfit_count = 0
    combos = list(combinations(range(block_count), block_count // 2))
    for train_blocks in combos:
        train_set = frozenset(train_blocks)
        train_rows = [row for block in sorted(train_set) for row in block_slices[block]]
        test_rows = [
            row
            for block in range(block_count)
            if block not in train_set
            for row in block_slices[block]
        ]
        train_scores = [column_sharpe(train_rows, column) for column in range(strategies)]
        test_scores = [column_sharpe(test_rows, column) for column in range(strategies)]
        # Of the columns tied for best in sample, the one that did worst out of sample.
        best = max(range(strategies), key=lambda c: (train_scores[c], -test_scores[c]))
        rank = 1 + sum(1 for score in test_scores if score < test_scores[best])
        if rank / (strategies + 1) <= 0.5:
            overfit_count += 1
    return overfit_count / len(combos)


@pytest.mark.parametrize(
    ("seed", "rows", "strategies", "block_count"),
    [
        (1, 400, 12, 8),
        (2, 400, 12, 10),
        (3, 250, 5, 6),
        (4, 613, 30, 8),  # rows not divisible by block_count
        (5, 64, 2, 8),
    ],
)
def test_fast_cscv_matches_the_literal_definition(
    seed: int, rows: int, strategies: int, block_count: int
) -> None:
    rng = random.Random(seed)
    matrix = [[rng.gauss(0.0004, 0.011) for _ in range(strategies)] for _ in range(rows)]

    fast = probability_of_backtest_overfitting(matrix, block_count=block_count)

    assert fast.pbo == pytest.approx(_reference_pbo(matrix, block_count=block_count))


def test_constant_columns_score_zero_like_the_reference() -> None:
    rng = random.Random(9)
    matrix = [[0.0, 0.005, rng.gauss(0.0, 0.01)] for _ in range(200)]

    assert probability_of_backtest_overfitting(matrix, block_count=8).pbo == pytest.approx(
        _reference_pbo(matrix, block_count=8)
    )


def test_column_order_does_not_change_pbo_when_trials_tie_in_sample() -> None:
    """Two trials flat over the same blocks both score zero there and tie for best.

    Taking the first of them made PBO depend on which was registered first.
    """

    rng = random.Random(3)
    matrix = []
    for row in range(64):
        flat = (row // 8) % 2 == 0
        first, second = (0.0 if flat else rng.gauss(0.0, 0.01) for _ in range(2))
        matrix.append([first, second, -0.01 + rng.gauss(0.0, 0.001)])

    values = {
        probability_of_backtest_overfitting(
            [[row[i] for i in order] for row in matrix], block_count=8
        ).pbo
        for order in permutations(range(3))
    }

    assert len(values) == 1
    assert values.pop() == pytest.approx(_reference_pbo(matrix, block_count=8))


def _exact_pbo(matrix: list[list[float]], *, block_count: int) -> float:
    """CSCV in rational numbers: equal Sharpes are equal, whatever the platform rounds."""

    columns = range(len(matrix[0]))
    size = len(matrix) // block_count

    def score(column: int, blocks: tuple[int, ...]) -> Fraction:
        values = [
            Fraction(row[column]) for b in blocks for row in matrix[b * size : (b + 1) * size]
        ]
        mean = sum(values, Fraction(0)) / len(values)
        spread = sum(((v - mean) ** 2 for v in values), Fraction(0)) / len(values)
        # Orders like the Sharpe ratio and needs no square root.
        return mean * abs(mean) / spread

    combos = list(combinations(range(block_count), block_count // 2))
    overfit_count = 0
    for train in combos:
        test = tuple(b for b in range(block_count) if b not in train)
        in_sample = [score(c, train) for c in columns]
        out_of_sample = [score(c, test) for c in columns]
        best = max(in_sample)
        chosen = min(o for i, o in zip(in_sample, out_of_sample, strict=True) if i == best)
        rank = 1 + sum(o < chosen for o in out_of_sample)
        overfit_count += rank / (len(matrix[0]) + 1) <= 0.5
    return overfit_count / len(combos)


@pytest.mark.parametrize("seed", range(8))
def test_ties_are_found_although_rounding_hides_them(seed: int) -> None:
    """Two trials that differ only in the first block score the same wherever it is left out.

    Each column is shifted by its own first value, so the two scores differ in
    the last bits. Missing the tie made PBO too low, by an amount that depended
    on the platform.
    """

    rng = random.Random(seed)
    first = [rng.gauss(0.001, 0.01) for _ in range(48)]
    second = [rng.gauss(0.001, 0.01) for _ in range(8)] + first[8:]
    matrix = [
        [first[row], second[row], *(rng.gauss(0.0, 0.01) for _ in range(3))] for row in range(48)
    ]

    assert probability_of_backtest_overfitting(matrix, block_count=6).pbo == pytest.approx(
        _exact_pbo(matrix, block_count=6)
    )


def test_copies_of_a_trial_do_not_move_pbo() -> None:
    rng = random.Random(1)
    trials = [[rng.gauss(0.0009, 0.01) for _ in range(320)] for _ in range(10)]
    flat = [0.0] * 320

    def pbo(columns: list[list[float]]) -> float:
        matrix = [list(row) for row in zip(*columns, strict=True)]
        result = probability_of_backtest_overfitting(matrix, block_count=8)
        assert result.strategies == len(columns)
        return result.pbo

    for weak in (flat, min(trials, key=sum)):
        assert pbo([*trials, *[weak] * 11]) == pbo([*trials, weak])
    assert pbo([flat, flat]) == 1.0
