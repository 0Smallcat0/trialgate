"""Two strategies whose answer is known before the test runs.

They are the same code. Both pick entry hours at random and hold for 48 hours.
In PlantedEdge the ``edge`` parameter removes up to 30% of the entries that
would have lost, by reading the future: a real edge of a known size. In
PureNoise the same parameter removes entries by a coin toss, so nothing it does
can help. A method that works passes the first and fails the second.
This copy of PlantedEdge removes up to 100% instead of 30%.
"""

import zlib

import numpy as np
from freqtrade.strategy import IntParameter, IStrategy

HOLD = 48


class PlantedEdge100(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1h"
    minimal_roi = {"0": 10}
    stoploss = -0.3
    startup_candle_count = 0
    peek = True

    edge = IntParameter(0, 10, default=5, space="buy")

    def populate_indicators(self, dataframe, metadata):
        # Seeded by pair and hour, so every run draws the same numbers.
        hours = dataframe["date"].astype("datetime64[s, UTC]").astype("int64") // 3600
        base = np.random.default_rng(zlib.crc32(metadata["pair"].encode())).random((100_000, 3))
        draw = base[(hours - 440_000).to_numpy() % 100_000]
        dataframe["pick"] = draw[:, 0]
        dataframe["keep"] = draw[:, 1]
        loses = dataframe["close"].shift(-HOLD) < dataframe["open"].shift(-1)
        coin = draw[:, 2] < 0.5
        dataframe["bad"] = (loses if self.peek else coin).astype(int)
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        drop = (dataframe["bad"] == 1) & (dataframe["keep"] < 0.10 * self.edge.value)
        dataframe.loc[(dataframe["pick"] < 0.05) & ~drop, "enter_long"] = 1
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        return dataframe

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if (current_time - trade.open_date_utc).total_seconds() >= (HOLD - 1) * 3600:
            return "held 48 hours"
        return None
