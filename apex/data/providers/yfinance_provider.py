import pandas as pd
import yfinance as yf

from .base import OHLCV_COLUMNS, DataProvider


class YFinanceProvider(DataProvider):
    """Research-only data provider backed by Yahoo Finance via yfinance.

    Not suitable as the source of truth for anything beyond research/backtesting
    (see Volume II, Module 1 — Yahoo Finance is listed "research only").
    """

    def get_ohlcv(self, ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
        raw = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )

        if raw is None or raw.empty:
            raise ValueError(f"No data returned for {ticker!r} between {start} and {end}")

        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.xs(ticker, axis=1, level=-1) if ticker in raw.columns.get_level_values(-1) else raw.droplevel(-1, axis=1)

        df = raw.rename(columns=str.lower)[OHLCV_COLUMNS].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        df = df.sort_index()
        return df
