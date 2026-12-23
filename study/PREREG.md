# What was fixed before the first run

Question: of the strategy files in
[freqtrade/freqtrade-strategies](https://github.com/freqtrade/freqtrade-strategies),
how many show a backtest that luck does not explain?

This file was committed before any strategy was run on the study's data. The
workflow that runs the study starts from a later commit, so the order can be
checked. The code was tried out only on October to December 2020, which the study
does not use for a result. Changes made after this commit are listed at the end.

## Strategies

Every `.py` file in the repository at commit `0e5ccccd` (69 files). Files are
used unmodified. A file that does not run on freqtrade 2026.11 stays in the table with
the error it gave.

## Data

- Binance candles from data.binance.vision, each checked against Binance's checksum.
- Coins: BTC, ETH, BNB, XRP, ADA, DOGE, SOL, LTC against USDT. They are coins that were
  large in 2021 and still trade in 2026, which favors the strategies: nothing
  in the list went to zero.
- One-minute strategies get the first four coins only, because of the 16 GB of memory
  on the public runner.
- Strategies that go short, sit in the repository's `futures` folder or ask
  for a futures pair run on USDT perpetual futures with historical funding, at 1x
  leverage unless the strategy sets its own. The rest run on spot.
- In-sample: 2021-01-01 to 2024-12-31.
- Holdout: 2025-01-01 to 2026-11-30. Never shown to the optimizer.

## Costs

0.10% per side on spot and 0.05% per side on futures, Binance's base rates. No slippage
is charged, which also favors the strategies.

## Runs

1. The file as published, on both periods.
2. freqtrade hyperopt: 100 epochs, `--spaces default`, `SharpeHyperOptLossDaily`, random
   state 42, four workers. For a file with no parameters of its own this
   tunes the take-profit table and the stop loss.
3. All 100 epochs go into a trialgate registry. trialgate judges the epoch
   freqtrade itself ranks first, with 100 as the number of trials.
4. That epoch's settings, on the holdout, once.

The account is 10,000 USDT split evenly over as many slots as there are coins.

## Pass rule

A strategy **survives** when all of these hold for freqtrade's pick:

- trialgate's default gates pass: at least 1,000 days with a closed
  trade (gate 2), PBO at most 0.05 (gate 3), deflated Sharpe at least 0.95 (gate 4), costs
  declared (gate 8), deflated Sharpe at least 0.95 at twice the costs (gate 9);
- it makes money after costs on the holdout;
- it is not in the repository's own `lookahead_bias` folder, and freqtrade's
  `lookahead-analysis` finds no bias in it.

Every gate's value is published, so a reader who prefers a looser rule
can apply it. The count under the loosest reasonable rule (deflated Sharpe
at least 0.95 and a profitable holdout) is reported next to the main one.

The other verdicts, first match wins:

| Verdict | Meaning |
| --- | --- |
| did not run | the file fails on freqtrade 2026.11 |
| too slow | one backtest over 60 minutes, or 100 epochs over 100 minutes, on a 4-core public runner |
| uses future data | the `lookahead_bias` folder, or found by `lookahead-analysis` |
| never traded | no epoch made a trade |
| loses money | even the best of 100 settings lost money in-sample |
| luck not ruled out | gate 3 or gate 4 fails |
| too few trading days | gates 3 and 4 pass, gate 2 fails |
| costs eat it | gates 2 to 4 pass, gate 9 fails |
| fails on new data | every gate passes, the holdout loses money |
| survives | all of the above cleared |

`lookahead-analysis` is run on the files that would otherwise survive or fall
under "fails on new data".

## Controls

Two strategies with a known answer go through the same steps
(`study/controls`). Both enter at random hours and hold for 48 hours.
`PlantedEdge` skips up to 30% of the losing entries by reading the future.
`PureNoise` is the same code skipping by a coin toss. If `PlantedEdge`
does not survive, or `PureNoise` does, the study does not count.

## Repeat

Three strategies, drawn with `random.Random(42).sample` from the sorted names of the
files that ran to the end, are run again from a fresh download. The verdicts must match.

## Changes after this commit

1. **The planted edge was too small, so two larger ones were added.** On the first
   run `PureNoise` failed, as it should. `PlantedEdge` failed too: deflated Sharpe
   0.35, and a loss of 57% on the holdout, in which the coins themselves lost 56%.
   Skipping 30% of the losing entries is not enough to make money buying coins that
   halve, so there was no profitable edge for the method to find. By the rule
   above this study would not count. `PlantedEdge60` and `PlantedEdge90` skip up to 60%
   and 90% and were added after that result was seen. The three together show how
   large an edge has to be before this test accepts it. The rule for the strategies did not change.
2. **Fewer workers when memory runs out.** Some files need more than the runner's
   16 GB with four hyperopt workers and killed the machine. They are run again
   with two workers, or one. `results.csv` gives the number.
3. **The repeat was drawn before the last files finished.** The three strategies were
   drawn from the 50 that had finished by 19:05 UTC on 22 December 2026. The draw is
   in `study/RUN`.
4. **`lookahead-analysis` was not run.** No file would otherwise have survived or
   fallen under "fails on new data", which is when the rule asks for it.
5. **One repeat got a longer time limit.** ASDTSRockwellTrading took 68 minutes in the
   first run and passed 100 on the runner of the repeat, so it was started once more
   with 220 minutes (run 51170578758). Nothing else about it changed.
6. **A fourth planted edge was added after all results were in.** `PlantedEdge90` failed
   only the gate at twice the costs. `PlantedEdge100` skips up to all of the losing entries and
   answers one question: is there any edge the full rule accepts? This paragraph was
   committed before it ran, and its result is reported whichever way it falls.
7. **A baseline of random entries was added after all results were in.** `random_entries.py`
   runs 1,000 bots that buy at random hours, because one random control does not show
   how much luck varies. It changes no verdict.
