"""Every fixed choice of the study in one place. PREREG.md explains them."""

import os

STRATEGIES_REPO = "https://github.com/freqtrade/freqtrade-strategies"
STRATEGIES_COMMIT = "0e5ccccd543c2b1311b6efe829f419237cb5a26f"

COINS = ("BTC", "ETH", "BNB", "XRP", "ADA", "DOGE", "SOL", "LTC")
COINS_1M = COINS[:4]  # 1-minute strategies: what fits in a 16 GB public runner

DATA_FIRST_MONTH = "2020-10"  # three months of warm-up before the first trade
DATA_LAST_MONTH = "2026-11"
IN_SAMPLE = "20210101-20250101"
HOLDOUT = "20250101-20261201"

EPOCHS = 100
RANDOM_STATE = 42
LOSS = "SharpeHyperOptLossDaily"
FEE = {"spot": 0.001, "futures": 0.0005}  # Binance base rate, per side
WALLET = 10_000
BACKTEST_LIMIT = 60 * 60  # seconds, for one backtest
HYPEROPT_LIMIT = int(os.environ.get("HYPEROPT_MINUTES", "100")) * 60  # for the 100 epochs

# Files whose own repository folder is named "lookahead_bias".
LOOKAHEAD_DIR = "lookahead_bias"


def freqtrade_config(mode: str, coins: tuple[str, ...]) -> dict:
    suffix = ":USDT" if mode == "futures" else ""
    config = {
        "stake_currency": "USDT",
        "stake_amount": "unlimited",
        "dry_run": True,
        "dry_run_wallet": WALLET,
        "max_open_trades": len(coins),
        "trading_mode": mode,
        "exchange": {
            "name": "binance",
            "pair_whitelist": [f"{coin}/USDT{suffix}" for coin in coins],
            "pair_blacklist": [],
        },
        "pairlists": [{"method": "StaticPairList"}],
        "entry_pricing": {"price_side": "same", "use_order_book": True},
        "exit_pricing": {"price_side": "same", "use_order_book": True},
        "dataformat_ohlcv": "feather",
        "internals": {},
    }
    if mode == "futures":
        config["margin_mode"] = "isolated"
    return config
