"""Download public Binance candles (data.binance.vision) into freqtrade's layout.

python study/data.py DATADIR [--only-1m | --skip-1m] [--months 2020-10 2020-12]
No account and no key. Every zip is checked against Binance's own CHECKSUM.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from config import COINS, COINS_1M, DATA_FIRST_MONTH, DATA_LAST_MONTH

BASE = "https://data.binance.vision/data"
COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def fetch(url: str) -> bytes | None:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
        except OSError:
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"could not download {url}")


def month_file(url: str) -> pd.DataFrame | None:
    raw = fetch(url)
    if raw is None:
        return None
    expected = fetch(url + ".CHECKSUM")
    if expected and expected.split()[0].decode() != hashlib.sha256(raw).hexdigest():
        raise RuntimeError(f"checksum mismatch: {url}")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        with archive.open(archive.namelist()[0]) as handle:
            frame = pd.read_csv(handle, header=None, low_memory=False)
    if not str(frame.iloc[0, 0]).isdigit():  # newer files carry a header row
        frame = frame.iloc[1:]
    return frame


def build(job: tuple[str, str, str, list[str], Path]) -> tuple[str, dict]:
    kind, symbol, interval, months, target = job
    if kind == "funding":
        urls = [
            f"{BASE}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{m}.zip"
            for m in months
        ]
    else:
        folder = {
            "spot": "spot/monthly/klines",
            "futures": "futures/um/monthly/klines",
            "mark": "futures/um/monthly/markPriceKlines",
        }[kind]
        urls = [f"{BASE}/{folder}/{symbol}/{interval}/{symbol}-{interval}-{m}.zip" for m in months]
    with ThreadPoolExecutor(12) as pool:
        frames = [frame for frame in pool.map(month_file, urls) if frame is not None]
    raw = pd.concat(frames, ignore_index=True)
    stamp = raw[0].astype("int64")
    stamp = stamp.where(stamp < 10**14, stamp // 1000)  # microseconds since 2025
    if kind == "funding":
        # freqtrade stores the rate in "open", stamped on the hour it was paid.
        out = pd.DataFrame({"date": stamp // 3_600_000 * 3_600_000, "open": raw[2].astype(float)})
        out[["high", "low", "close", "volume"]] = 0.0
    else:
        out = raw[[0, 1, 2, 3, 4, 5]].astype(float)
        out.columns = COLUMNS
        out["date"] = stamp
    out["date"] = pd.to_datetime(out["date"], unit="ms", utc=True).astype("datetime64[ms, UTC]")
    out = out.drop_duplicates("date").sort_values("date").reset_index(drop=True)[COLUMNS]
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_feather(target, compression="lz4")
    digest = hashlib.sha256(out.to_csv(index=False).encode()).hexdigest()
    return target.name, {
        "rows": len(out),
        "first": str(out["date"].iloc[0]),
        "last": str(out["date"].iloc[-1]),
        "sha256_of_csv": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datadir", type=Path)
    parser.add_argument("--only-1m", action="store_true")
    parser.add_argument("--skip-1m", action="store_true")
    parser.add_argument("--months", nargs=2, default=[DATA_FIRST_MONTH, DATA_LAST_MONTH])
    args = parser.parse_args()
    months = [str(m) for m in pd.period_range(args.months[0], args.months[1], freq="M")]
    root: Path = args.datadir
    jobs = []
    if not args.skip_1m:
        for coin in COINS_1M:
            jobs.append(("spot", f"{coin}USDT", "1m", months, root / f"{coin}_USDT-1m.feather"))
    if not args.only_1m:
        for coin in COINS:
            symbol, futures = f"{coin}USDT", root / "futures"
            for tf in ("5m", "15m", "30m", "1h", "4h", "12h", "1d"):
                jobs.append(("spot", symbol, tf, months, root / f"{coin}_USDT-{tf}.feather"))
            stem = f"{coin}_USDT_USDT"
            for tf in ("5m", "15m", "1h", "4h", "1d"):
                name = f"{stem}-{tf}-futures.feather"
                jobs.append(("futures", symbol, tf, months, futures / name))
            jobs.append(("mark", symbol, "1h", months, futures / f"{stem}-1h-mark.feather"))
            jobs.append(
                ("funding", symbol, "", months, futures / f"{stem}-1h-funding_rate.feather")
            )
        jobs.append(("spot", "ETHBTC", "1h", months, root / "ETH_BTC-1h.feather"))
    with ThreadPoolExecutor(4) as pool:
        manifest = dict(pool.map(build, jobs))
    name = "manifest-1m.json" if args.only_1m else "manifest.json"
    (root / name).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for file, row in sorted(manifest.items()):
        print(file, row["rows"], row["first"], row["last"])


if __name__ == "__main__":
    main()
