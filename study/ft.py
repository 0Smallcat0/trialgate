"""freqtrade's command line with Binance's market list read from markets.json.

Backtesting needs tick sizes and minimum orders, which freqtrade asks the
exchange for on start. Reading them from a snapshot makes a run repeatable, and
lets it work with the network switched off, which is how the strategies here
are run: they are other people's code.
"""

import json
import sys
from pathlib import Path

import ccxt
import ccxt.async_support

SNAPSHOT = json.loads((Path(__file__).parent / "markets.json").read_text())


async def _markets_async(self, params=None):
    return SNAPSHOT


async def _none_async(self, params=None):
    return None


ccxt.async_support.binance.fetch_markets = _markets_async
ccxt.async_support.binance.fetch_currencies = _none_async
ccxt.binance.fetch_markets = lambda self, params=None: SNAPSHOT
ccxt.binance.fetch_currencies = lambda self, params=None: None

if __name__ == "__main__":
    from freqtrade.main import main

    main(sys.argv[1:])
