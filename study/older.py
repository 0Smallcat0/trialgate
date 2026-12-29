"""The strategies that made money in both periods, on older data and with slippage.

    python study/older.py data DATADIR            download the candles
    python study/older.py run FILE DATADIR OUT    fourteen backtests of one file, as published

Written after the main results were in, because a reader asked for it. Slippage is
charged like a fee: 0.05% of the price, on the way in and on the way out.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from shutil import copy

import config as study
import pandas as pd
from data import build
from run_one import Runner, StepFailed, describe

SLIPPAGE = 0.0005
FEE = study.FEE["spot"]
OLD = ("BTC", "ETH")  # listed on Binance since August 2017
PERIODS = {
    "2018": "20180101-20190101",
    "2019": "20190101-20200101",
    "2020": "20200101-20210101",
    "2021-2024": study.IN_SAMPLE,
    "2025-2026": study.HOLDOUT,
}


def data(root: Path) -> None:
    jobs = []
    for coin in study.COINS:
        first = "2017-10" if coin in OLD else study.DATA_FIRST_MONTH
        months = [str(m) for m in pd.period_range(first, study.DATA_LAST_MONTH, freq="M")]
        for tf in ("5m", "1m") if coin in study.COINS_1M else ("5m",):
            jobs.append(("spot", f"{coin}USDT", tf, months, root / f"{coin}_USDT-{tf}.feather"))
    for job in jobs:
        name, row = build(job)
        print(name, row["rows"], row["first"], row["last"], flush=True)


def run(file: Path, root: Path, out: Path) -> None:
    info = describe(file)
    out.mkdir(parents=True, exist_ok=True)
    same = study.COINS_1M if info["timeframe"] == "1m" else study.COINS
    plan = [(OLD, period) for period in PERIODS]
    plan += [(same, period) for period in ("2021-2024", "2025-2026")]
    rows = []
    for coins, period in plan:
        for slippage in (0.0, SLIPPAGE):
            with tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                (work / "strategies").mkdir()
                copy(file, work / "strategies")
                runner = Runner(work, out, info, root.resolve(), 0, 1)
                runner.config.write_text(json.dumps(study.freqtrade_config("spot", coins)))
                study.FEE["spot"] = FEE + slippage
                row = {"strategy": info["strategy"], "coins": len(coins), "period": period}
                row["slippage"] = slippage
                try:
                    row.update(runner.backtest("a", PERIODS[period]))
                except StepFailed as error:
                    row["error"] = str(error)
                rows.append(row)
                print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(out / f"older-{info['strategy']}.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data(Path(sys.argv[2]))
    else:
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]).resolve())
