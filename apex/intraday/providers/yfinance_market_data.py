"""yfinance-backed MarketDataProvider (Phase 2).

Same caveat as apex.data.providers.yfinance_provider.YFinanceProvider:
research-only, not suitable as a source of truth for anything beyond
research/paper-trading. Intraday data via yfinance is additionally delayed
and rate-limited, and Yahoo only retains 1-minute history for ~7 days and
5/15/30/60-minute history for ~60 days -- this provider does not work
around those limits, it surfaces whatever yfinance actually returns.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.providers.base import MarketDataProvider, ProviderHealth

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class YFinanceMarketDataProvider(MarketDataProvider):
    def __init__(self) -> None:
        self._connected = False

    def connect(self) -> None:
        self._connected = True  # yfinance is stateless REST -- nothing to establish

    def disconnect(self) -> None:
        self._connected = False

    def get_bars(self, ticker: str, interval: BarInterval, start: pd.Timestamp, end: pd.Timestamp) -> list[Bar]:
        raw = yf.download(ticker, start=start, end=end, interval=interval.value, auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return []

        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.xs(ticker, axis=1, level=-1) if ticker in raw.columns.get_level_values(-1) else raw.droplevel(-1, axis=1)
        df = raw.rename(columns=str.lower)[OHLCV_COLUMNS].copy()

        received = pd.Timestamp.now(tz="UTC")
        bars = []
        for ts, row in df.iterrows():
            market_ts = pd.Timestamp(ts)
            market_ts = market_ts.tz_localize("UTC") if market_ts.tzinfo is None else market_ts.tz_convert("UTC")
            bars.append(Bar(
                ticker=ticker, interval=interval,
                market_timestamp=market_ts, received_timestamp=received,
                open=float(row["open"]), high=float(row["high"]),
                low=float(row["low"]), close=float(row["close"]),
                volume=float(row["volume"]),
            ))
        bars.sort(key=lambda b: b.market_timestamp)
        return bars

    def get_latest_bar(self, ticker: str, interval: BarInterval) -> Bar | None:
        end = pd.Timestamp.now(tz="UTC")
        start = end - (interval.timedelta * 5)  # a few bars of lookback margin
        bars = self.get_bars(ticker, interval, start, end)
        return bars[-1] if bars else None

    def get_quote(self, ticker: str) -> Quote | None:
        # yfinance does not reliably provide a live bid/ask via this API;
        # `last` is derived from the most recent 1-minute bar's close rather
        # than inventing a bid/ask APEX cannot actually observe (bid/ask
        # stay None, per the module docstring's honesty requirement).
        bar = self.get_latest_bar(ticker, BarInterval.ONE_MINUTE)
        if bar is None:
            return None
        return Quote(
            ticker=ticker, market_timestamp=bar.market_timestamp,
            received_timestamp=pd.Timestamp.now(tz="UTC"), last=bar.close,
        )

    def health_check(self) -> ProviderHealth:
        try:
            raw = yf.download("SPY", period="1d", interval="1d", progress=False)
            if raw is None or raw.empty:
                return ProviderHealth(False, "yfinance returned no data for health-check ticker SPY")
            return ProviderHealth(True)
        except Exception as exc:
            return ProviderHealth(False, f"{type(exc).__name__}: {exc}")
