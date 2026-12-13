from abc import ABC, abstractmethod

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataProvider(ABC):
    """Common interface every market data provider must implement.

    Returned DataFrames are indexed by tz-naive daily Timestamp (UTC-normalized
    trading date), sorted ascending, with columns exactly OHLCV_COLUMNS. Prices
    are adjusted for splits and dividends.
    """

    @abstractmethod
    def get_ohlcv(self, ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
        raise NotImplementedError
