# SPEC: the threshold verdict of `evaluate_gates`

This is the wall between the two rooms. It says what the function does, from
the outside. It contains no code, no line numbers and no names taken from the
implementation. Room B builds from this file alone.

## What is built

One function, `evaluate_gates(*, observations, pbo, deflated_sharpe,
stop_breach=None, min_observations=1000, max_pbo=0.05, min_dsr=0.95,
max_stop_breach=0.10)`. All arguments are keyword-only. It judges numbers that
were computed elsewhere against thresholds and returns a report.

## Inputs

- `observations`: how many periods carried evidence (a whole number >= 0).
- `pbo`: probability of backtest overfitting, a number in [0, 1]. It arrives
  already computed. For the record, the computation settles ties this way: when
  several columns are tied for best in sample, the one that ranks worst out of
  sample is counted.
- `deflated_sharpe`: deflated Sharpe ratio, a number in [0, 1].
- `stop_breach`: probability of touching the stop line, a number in [0, 1], or
  `None` when no stop-loss policy was given.
- `min_observations`, `max_pbo`, `min_dsr`, `max_stop_breach`: the thresholds.
  Defaults are the values shown in the signature.

## Output

A report with:

- `checks`: an ordered sequence of verdicts. Each verdict has `gate` (a name),
  `passed` (true/false), `observed` (a float), `threshold` (a float) and
  `comparison` (the text `">="` or `"<="`, the direction that passes).
- `passed`: true exactly when every verdict in `checks` passed.

## Behaviour

The verdicts come in this order, and the first three are always present.

1. Gate named `data floor (gate 2)`. Passes when `observations` is greater
   than or equal to `min_observations`. `comparison` is `">="`. `observed` is
   `observations` as a float and `threshold` is `min_observations` as a float.
2. Gate named `PBO (gate 3)`. Passes when `pbo` is less than or equal to
   `max_pbo`. `comparison` is `"<="`.
3. Gate named `DSR (gate 4)`. Passes when `deflated_sharpe` is greater than or
   equal to `min_dsr`. `comparison` is `">="`.
4. Only when `stop_breach` is not `None`: gate named
   `stop-line survivability (gate 7)`. Passes when `stop_breach` is less than
   or equal to `max_stop_breach`. `comparison` is `"<="`.

A value exactly equal to its threshold passes. A value that misses by any
amount, however small, fails. One gate failing does not change the others'
verdicts; it only makes `passed` false.

## Worked examples

| observations | pbo  | deflated_sharpe | stop_breach | gates that fail | report.passed |
|--------------|------|-----------------|-------------|-----------------|---------------|
| 1848         | 0.02 | 0.97            | None        | none            | true          |
| 400          | 0.02 | 0.97            | None        | data floor      | false         |
| 1848         | 0.55 | 0.97            | None        | PBO             | false         |
| 1848         | 0.02 | 0.60            | None        | DSR             | false         |
| 1000         | 0.05 | 0.95            | 0.10        | none            | true          |
| 999          | 0.05 | 0.95            | 0.10        | data floor      | false         |
| 1000         | 0.0501 | 0.95          | 0.10        | PBO             | false         |
| 1000         | 0.05 | 0.9499          | 0.10        | DSR             | false         |
| 1000         | 0.05 | 0.95            | 0.1001      | stop-line       | false         |
| 500          | 0.08 | 0.90            | None        | none, with min_observations=250, max_pbo=0.10, min_dsr=0.85 | true |

## Unknowns

- Behaviour for values outside the stated ranges (negative counts, NaN) is not
  specified here.
- The wording of any explanatory text on a verdict is not part of this
  contract.
