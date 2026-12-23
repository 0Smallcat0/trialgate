"""What would buying at random hours have made? python study/random_entries.py [--runs 1000]

Each bot is study/controls/PureNoise.py with its own random numbers: on every hour and
coin without an open trade it buys with a chance of 4.6%, sells 47 hours later or at -30%,
and splits the account evenly over the eight coins. Fees are the study's 0.10% per side.

The rules are re-implemented here because 1,000 freqtrade backtests would take days. To show
that both agree, the first line printed is PureNoise's own draw: freqtrade made +356% and
-63% with it (results.csv), in 4,120 trades in the first period.
"""

from __future__ import annotations

import argparse
import csv
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from config import COINS, FEE, HOLDOUT, IN_SAMPLE
from data import BASE, month_file

HERE = Path(__file__).resolve().parent
CHANCE = 0.05 * (1 - 0.5 * 0.15)  # PureNoise's entry chance as published
HOURS_HELD, STOP, FREE_SHARE = 47, 0.70, 0.99


def candles() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Hourly open, low and close, one column per coin."""
    months = [str(m) for m in pd.period_range("2020-12", "2026-11", freq="M")]
    jobs = [(coin, month) for coin in COINS for month in months]

    def one(job: tuple[str, str]) -> pd.DataFrame:
        coin, month = job
        raw = month_file(f"{BASE}/spot/monthly/klines/{coin}USDT/1h/{coin}USDT-1h-{month}.zip")
        if raw is None:
            raise RuntimeError(f"no candles for {coin} {month}")
        frame = raw[[0, 1, 3, 4]].astype(float)
        frame.columns = ["hour", "open", "low", "close"]
        frame["hour"] = frame["hour"].where(frame["hour"] < 1e14, frame["hour"] // 1000)
        return frame.assign(hour=(frame["hour"] // 3_600_000).astype(int), coin=coin)

    with ThreadPoolExecutor(12) as pool:
        table = pd.concat(pool.map(one, jobs)).drop_duplicates(["coin", "hour"])
    wide = {
        k: table.pivot(index="hour", columns="coin", values=k)[list(COINS)].ffill()
        for k in ("open", "low", "close")
    }
    return wide["open"].index.to_numpy(), {k: v.to_numpy() for k, v in wide.items()}


def simulate(
    hours: np.ndarray,
    price: dict[str, np.ndarray],
    period: str,
    signal: Callable[[int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Total return and number of trades of every bot; signal(i) is bots x coins."""
    first, last = (
        int(np.searchsorted(hours, pd.Timestamp(day, tz="UTC").timestamp() // 3600))
        for day in period.split("-")
    )
    shape, fee, slots = signal(first).shape, FEE["spot"], len(COINS)
    cash, trades = np.ones(shape[0]), np.zeros(shape[0], int)
    coins, stake, entry = np.zeros(shape), np.zeros(shape), np.full(shape, np.nan)
    age = np.full(shape, -1)
    for i in range(first, last):
        held = age >= 0
        age[held] += 1
        timed = held & (age >= HOURS_HELD)
        stopped = held & ~timed & (price["low"][i] <= entry * STOP)
        done = timed | stopped
        if done.any():
            at = np.where(timed, price["open"][i], np.minimum(entry * STOP, price["open"][i]))
            cash += np.where(done, coins * np.nan_to_num(at) * (1 - fee), 0).sum(1)
            trades += done.sum(1)
            coins[done], stake[done], age[done] = 0, 0, -1
        enter = signal(i - 1) & (age < 0) & ~done
        for c in np.nonzero(enter.any(0))[0]:
            size = np.minimum((cash + stake.sum(1)) * FREE_SHARE / slots, cash / (1 + fee))
            size = np.where(enter[:, c], np.maximum(size, 0), 0)
            new = enter[:, c]
            coins[new, c] = size[new] / price["open"][i, c]
            stake[new, c], entry[new, c], age[new, c] = size[new], price["open"][i, c], 0
            cash -= size * (1 + fee)
    cash += (coins * price["close"][last - 1] * (1 - fee)).sum(1)
    return cash - 1, trades + (age >= 0).sum(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1000)
    runs = parser.parse_args().runs
    hours, price = candles()

    draws = [np.random.default_rng(zlib.crc32(f"{c}/USDT".encode())) for c in COINS]
    table = np.stack([draw.random((100_000, 3)) for draw in draws], axis=1)

    def pure_noise(i: int) -> np.ndarray:
        pick, keep, coin = table[(hours[i] - 440_000) % 100_000].T
        return ((pick < 0.05) & ~((coin < 0.5) & (keep < 0.15)))[None, :]

    with (HERE / "results.csv").open(encoding="utf-8", newline="") as handle:
        files = [
            row
            for row in csv.DictReader(handle)
            if row["published_profit_holdout"]
            and row["folder"] not in ("controls", "lookahead_bias")
            and row["verdict"] != "never traded"
        ]
    first = np.array([float(row["published_profit_in_sample"]) for row in files])
    second = np.array([float(row["published_profit_holdout"]) for row in files])
    for period, returns in ((IN_SAMPLE, first), (HOLDOUT, second)):
        own, count = simulate(hours, price, period, pure_noise)
        print(f"{period}: PureNoise's own draw {own[0]:+.0%} in {count[0]:,} trades")
        rng = np.random.default_rng(7)
        bots, count = simulate(
            hours, price, period, lambda i, rng=rng: rng.random((runs, len(COINS))) < CHANCE
        )
        low, middle, high = np.percentile(bots, [5, 50, 95])
        print(f"  {runs:,} random bots: {(bots > 0).sum():,} made money, median {middle:+.0%}")
        print(f"  5% to 95%: {low:+.0%} to {high:+.0%}, median {np.median(count):,.0f} trades")
        print(f"  above that median: {(returns > middle).sum()} of {len(files)} files, and")
        winners = returns[first > 0]
        print(f"  {(winners > middle).sum()} of the {len(winners)} that made money in 2021-2024")


if __name__ == "__main__":
    main()
