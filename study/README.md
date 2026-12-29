# Do freqtrade's shared strategies survive new data?

[freqtrade/freqtrade-strategies](https://github.com/freqtrade/freqtrade-strategies)
is where many people get their first trading bot strategy. We ran all 69 files in it on eight
large coins (four for the 1-minute strategies), over 2021-2024 and then over January 2025 to November 2026.

- **56 strategies ran and traded as published, not counting the four in the repository's
  own `lookahead_bias` folder. 18 made money in 2021-2024. 3 of those 18
  made money afterwards.** No strategy that lost money first made money later.
- **None of the 69 passed the rule we wrote down before the first run.**
- **Three passed the looser rule we also wrote down:** `CombinedBinHAndCluc` (+27% on the
  new data after tuning), `ClucMay72018` (+6%) and `BinHV45` (+0.3%). They are one
  idea: `CombinedBinHAndCluc` is the other two put together. All three buy a sharp drop
  below the lower Bollinger band.

![Return per year before and after 2025, one dot per strategy](chart.png)

The eight coins fell 56% on average in the second period, and nearly all of these strategies
can only buy. That explains part of the losses, but 30 of the 56 did worse than just
holding the coins. In 2021-2024, when the coins rose, 55 of the 56 did worse than holding them.

## Compared with buying at random hours

[random_entries.py](random_entries.py) runs 1,000 bots that buy at random hours, hold for two
days, and pay the same fees on the same eight coins. It was written after the results were in.

| | 2021-2024 | 2025-2026 |
| --- | ---: | ---: |
| Random bots that made money | 997 of 1,000 | 0 of 1,000 |
| Median random bot | +190% | -66% |
| Strategies above that median | 6 of 56 | 34 of 56 |
| The same, for the 18 that made money in 2021-2024 | 6 of 18 | 17 of 18 |

In 2021-2024 almost anything that bought these coins made money, so a profit in that period says
little. It was not worthless either: afterwards 17 of the 18 did better than the median random
bot, against 17 of the 38 that had lost money. Every strategy that lost money in the first
period lost money in the second.

Trading often was the clearest warning sign. Of the 28 strategies with the fewest trades in
2021-2024, 15 made money in that period. Of the 28 with the most, 3 did. Their median is 9,147
trades. At 0.10% per side on an eighth of the account, that is more than twice the account
in fees.

## What was done

Each file was backtested as published. Then freqtrade's hyperopt tried 100 settings on
2021-2024, trialgate judged the best one with all 100 counted, and that one was run on
2025-2026, which the optimizer never saw. Fees are Binance's base rates.
The rules, the coins and the dates are in [PREREG.md](PREREG.md), committed
before the first run.

| Verdict | Files | Meaning |
| --- | ---: | --- |
| survives | 0 | passes every gate and makes money on new data |
| luck not ruled out | 25 | the best of 100 settings made money in 2021-2024 but failed a gate: too few trading days, a gain that trying 100 settings can produce by chance, or a ranking of settings that did not hold up from one part of the data to another |
| loses money | 21 | even the best of 100 settings lost money in 2021-2024 |
| too slow | 10 | 100 settings did not finish in 100 minutes on a public runner |
| did not run | 6 | the file fails on freqtrade 2026.11 |
| uses future data | 4 | in the repository's own `lookahead_bias` folder |
| never traded | 3 | |

## How far to trust the test

Five strategies with a known answer went through the same steps. All enter at random hours.

| Control | What it does | New data | Verdict |
| --- | --- | ---: | --- |
| PureNoise | nothing but chance | -67% | rejected, correctly |
| PlantedEdge | skips up to 30% of its losing trades | -57% | rejected; the edge was too small to make money |
| PlantedEdge60 | skips up to 60% | +13% | rejected |
| PlantedEdge90 | skips up to 90% | +973% | passes the luck gates, rejected by the cost gate |
| PlantedEdge100 | skips up to 100% | +1,960% | survives, correctly |

PREREG.md says the study does not count if `PlantedEdge` fails, and it failed. So the verdict
column says more about the rule than about the strategies. The returns are plain backtests
and do not use the rule.

PlantedEdge100 shows that the full rule can say yes. It was added after the other results
were in. PlantedEdge90 got a wrong answer: the rule turned away a strategy that made ten
times its money on new data. So "none of 69" shows how strict the rule is as much as
how weak the strategies are. The cause is the deflated Sharpe ratio: it raises the bar by
how much the 100 results differ, and tuning a stop loss makes them differ a lot. The data
gate is strict too: it wants 1,000 days with a closed trade in four years, and only 3 of
the 25 had that. The returns on new data do not depend on any of this, which is why they
come first here.

## Every file

Total return after fees, not per year. "Tuned" is the best of 100 settings on 2021-2024.
[results.csv](results.csv) has every number, including the error of each
file that did not run.

The PBO and deflated Sharpe columns were computed before trialgate 0.7.1, which counts
settings with equal returns once. Judged again from the same registries, 19 of the 55
judged files get other values there, and none passes or fails a gate it did not before.

| Strategy | As published, 2021-2024 | As published, 2025-2026 | Tuned, 2021-2024 | Tuned, 2025-2026 | PBO | Deflated Sharpe | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ADXMomentum | -37% | -55% | +206% | -35% | 0.05 | 0.15 | luck not ruled out |
| AdxSmas | -61% | -50% | -54% | -56% | 0.11 | 0.00 | loses money |
| AlmgrenChrissStrategy | -99% | -81% |  |  |  |  | too slow |
| ASDTSRockwellTrading | -100% | -100% | -100% | -100% | 0.88 | 0.00 | loses money |
| AverageStrategy | +252% | -38% | +25% | -21% | 0.86 | 0.44 | luck not ruled out |
| AwesomeMacd | +139% | -55% | +107% | -61% | 0.11 | 0.30 | luck not ruled out |
| Bandtastic | -91% | -95% | +22% | -13% | 0.15 | 0.00 | luck not ruled out |
| BbandRsi | +9% | -37% | -15% | -54% | 0.27 | 0.01 | loses money |
| BinHV27 | -29% | -59% | -51% | -61% | 0.03 | 0.00 | loses money |
| BinHV45 | +3% | +1% | +74% | +0.3% | 0.44 | 1.00 | luck not ruled out |
| BreakEven | +0.0% | +0.0% |  |  |  |  | never traded |
| CCIStrategy | -69% | -63% |  |  |  |  | too slow |
| ClucMay72018 | -10% | -6% | +348% | +6% | 0.52 | 1.00 | luck not ruled out |
| CMCWinner | -58% | -52% | -24% | -57% | 0.17 | 0.02 | loses money |
| CofiBitStrategy | -99% | -96% | -81% | -77% | 0.00 | 0.00 | loses money |
| CombinedBinHAndCluc | +114% | +11% | +780% | +27% | 0.27 | 1.00 | luck not ruled out |
| CustomStoplossWithPSAR | +1,299% | -61% | +107% | -70% | 0.02 | 0.01 | luck not ruled out |
| DevilStra | +70% | -35% | +402% | -35% | 0.38 | 0.64 | uses future data |
| Diamond | -26% | -31% | +212% | -12% | 0.00 | 0.00 | luck not ruled out |
| DoesNothingStrategy | +0.0% | +0.0% |  |  |  |  | never traded |
| EMASkipPump | -100% | -99% | -100% | -99% | 0.66 | 0.00 | loses money |
| FAdxSmaStrategy | -16% | -11% | +4% | +0.3% | 0.15 | 0.00 | luck not ruled out |
| FixedRiskRewardLoss |  |  |  |  |  |  | did not run |
| FOttStrategy | +0.0% | +0.0% |  |  |  |  | never traded |
| FReinforcedStrategy |  |  |  |  |  |  | did not run |
| Freqtrade_backtest_validation_freqtrade1 | +299% | -59% | +37% | -72% | 0.08 | 0.00 | luck not ruled out |
| FSampleStrategy | +214% | -53% | -8% | -53% | 0.44 | 0.07 | loses money |
| FSupertrendStrategy | +118% | -19% |  |  |  |  | too slow |
| GodStra |  |  |  |  |  |  | did not run |
| GodStraHo |  |  |  |  |  |  | did not run |
| GodStraNew | +7% | +5% | +2% | +1% | 0.66 | 0.38 | uses future data |
| Heracles |  |  |  |  |  |  | did not run |
| hlhb | -10% | -21% | -4% | -21% | 0.48 | 0.00 | loses money |
| HourBasedStrategy | -89% | -87% | +334% | -73% | 0.13 | 0.08 | luck not ruled out |
| InformativeSample | -99% | -88% | -14% | -76% | 0.00 | 0.00 | loses money |
| Low_BB | +36% | -4% | +57% | -1% | 0.61 | 1.00 | luck not ruled out |
| mabStra | -15% | -79% | +107% | +0.0% | 0.18 | 0.40 | luck not ruled out |
| MACDStrategy | -34% | -73% | +7% | +0.0% | 0.29 | 0.37 | luck not ruled out |
| MACDStrategy_crossed | -72% | -65% | -61% | -59% | 0.00 | 0.00 | loses money |
| multi_tf |  |  |  |  |  |  | did not run |
| MultiMa | +331% | -41% | +979% | -32% | 0.17 | 1.00 | luck not ruled out |
| MultiRSI | -98% | -84% | -92% | -84% | 0.00 | 0.00 | loses money |
| PatternRecognition | +23% | -54% | +3% | +0.0% | 0.78 | 0.07 | luck not ruled out |
| PowerTower | +111% | -32% | +128% | -39% | 0.29 | 0.00 | luck not ruled out |
| Quickie | -48% | -77% | -43% | -75% | 0.00 | 0.00 | loses money |
| ReinforcedAverageStrategy | +23% | -8% | +8% | -18% | 0.53 | 0.28 | luck not ruled out |
| ReinforcedQuickie | -44% | -42% | -32% | -38% | 0.24 | 0.00 | loses money |
| ReinforcedSmoothScalp | -80% | -59% |  |  |  |  | too slow |
| Scalp | -100% | -100% |  |  |  |  | too slow |
| Simple | -95% | -91% | -92% | -94% | 0.00 | 0.00 | loses money |
| SmoothOperator | -93% | -82% | -83% | -79% | 0.00 | 0.00 | loses money |
| SmoothScalp | -99% | -96% |  |  |  |  | too slow |
| Strategy001 | -95% | -84% | -64% | -78% | 0.00 | 0.00 | loses money |
| Strategy001_custom_exit | -97% | -88% |  |  |  |  | too slow |
| Strategy002 | -16% | -31% | +6% | -28% | 0.45 | 0.07 | luck not ruled out |
| Strategy003 | -33% | -28% | -30% | -40% | 0.31 | 0.00 | loses money |
| Strategy004 | -32% | -52% | +72% | -39% | 0.22 | 0.33 | luck not ruled out |
| Strategy005 | -72% | -71% | +4% | -6% | 0.40 | 0.00 | luck not ruled out |
| Supertrend | +124% | -59% |  |  |  |  | too slow |
| SwingHighToSky | -53% | -66% | +47% | +6% | 0.22 | 0.00 | luck not ruled out |
| TDSequentialStrategy | -64% | -68% | -50% | -62% | 0.38 | 0.01 | loses money |
| TechnicalExampleStrategy | -100% | -100% | -100% | -100% | 0.53 | 0.00 | loses money |
| TrendFollowingStrategy | +114% | -67% |  |  |  |  | too slow |
| TrendRiderStrategy | -79% | -46% | -44% | -18% | 0.26 | 0.00 | loses money |
| TWAPStrategy | -96% | -89% |  |  |  |  | too slow |
| UniversalMACD | +169% | +4% | +200% | +2% | 0.00 | 0.07 | luck not ruled out |
| VolatilitySystem | +4,067% | -38% | +19% | -29% | 0.48 | 0.31 | luck not ruled out |
| wtc | -24% | -36% | -6% | -49% | 0.92 | 0.11 | uses future data |
| Zeus | +50% | +7% | +664% | +7% | 0.06 | 0.52 | uses future data |
| PlantedEdge (control) | +609% | -57% | +451% | -57% | 0.00 | 0.35 | luck not ruled out |
| PlantedEdge100 (control) | +6,972% | +44% | +464,818% | +1,960% | 0.00 | 1.00 | survives |
| PlantedEdge60 (control) | +1,328% | -45% | +1,840% | +13% | 0.00 | 0.68 | luck not ruled out |
| PlantedEdge90 (control) | +5,195% | +11% | +173,149% | +973% | 0.00 | 0.99 | costs eat it |
| PureNoise (control) | +356% | -63% | +23% | -67% | 0.02 | 0.02 | luck not ruled out |

## Older data and slippage

A reader asked for both after the results were out. [older.py](older.py) runs the three strategies
that made money in both periods, as published, on BTC and ETH in 2018, 2019 and 2020 and again with
0.05% slippage per side. [older.csv](older.csv) has every run.

BTC and ETH, half the account each, after fees and 0.05% slippage per side:

| Strategy | 2018 | 2019 | 2020 |
| --- | ---: | ---: | ---: |
| CombinedBinHAndCluc | -33% | -15% | -19% |
| UniversalMACD | +14% | +13% | -8% |
| BinHV45 | +5% | -6% | -17% |

BTC and ETH themselves returned -77%, +46% and +388% on average in those years.

The coins of the main study, 2025-2026:

| Strategy | Trades | No slippage | 0.05% per side |
| --- | ---: | ---: | ---: |
| CombinedBinHAndCluc | 327 | +11% | +7% |
| UniversalMACD | 271 | +4% | +1% |
| BinHV45 | 28 | +1% | -1% |

These years are not clean new data. `CombinedBinHAndCluc` and `BinHV45` have been in the repository
since June 2018, but the versions tested here are later: the first had its profit target and stop
changed in August 2019, the second its entry thresholds in August 2021. `UniversalMACD` was added in
February 2023. Only 2025-2026 comes after all three.

## Run it yourself

```bash
git clone https://github.com/0Smallcat0/trialgate
cd trialgate
study/run.sh MultiMa        # one strategy, about 10 minutes with the download
study/run.sh                # all of them, about two days on 4 cores
```

It needs Linux and Python 3.12, and no account or key. For your own strategy, run your
hyperopt as usual and then:

```bash
pip install trialgate
trialgate import-freqtrade user_data/hyperopt_results --registry state/registry.jsonl
```

It prints the command that judges the setting freqtrade picked.

Three strategies drawn at random were run again on fresh machines with a fresh download of
the prices. BinHV27 gave the same numbers. SwingHighToSky got the same verdict with other
numbers (+4% instead of +6% on new data): that machine had memory for two workers instead
of four, and freqtrade then tries other settings. So read a tuned number as one draw. The
as-published numbers involve no tuning. ASDTSRockwellTrading, which loses everything as
published, ran past the 100 minutes on the second machine, so its tuning is not repeated.

This is a test on one set of coins and two periods. It is not investment advice, and a
strategy that failed here may do better on other coins.
