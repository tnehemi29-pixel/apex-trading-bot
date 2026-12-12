"""Intraday bar/quote data model (Phase 2 -- see research/intraday_v1_spec.md).

Pure data shapes only. `market_timestamp` (when the bar's period actually
occurred, exchange time) is always kept separate from `received_timestamp`
(when APEX fetched/observed it) -- collapsing the two would make it
impossible to measure ingestion latency or notice look-ahead bugs later
(spec Phase 2, section 12).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

import pandas as pd


class BarInterval(str, Enum):
    """Values are yfinance's own interval strings (the only provider
    implemented so far) so no translation layer is needed when calling it;
    a future non-yfinance provider maps its own interval names onto these
    members instead of the other way around.
    """
    ONE_MINUTE = "1m"
    FIVE_MINUTES = "5m"
    FIFTEEN_MINUTES = "15m"
    THIRTY_MINUTES = "30m"
    HOURLY = "60m"

    @property
    def timedelta(self) -> timedelta:
        return _INTERVAL_TIMEDELTAS[self]


_INTERVAL_TIMEDELTAS = {
    BarInterval.ONE_MINUTE: timedelta(minutes=1),
    BarInterval.FIVE_MINUTES: timedelta(minutes=5),
    BarInterval.FIFTEEN_MINUTES: timedelta(minutes=15),
    BarInterval.THIRTY_MINUTES: timedelta(minutes=30),
    BarInterval.HOURLY: timedelta(hours=1),
}


@dataclass(frozen=True)
class Bar:
    """One OHLCV bar for one ticker/interval. `vwap`/`bid`/`ask` are None
    when the provider does not supply them -- never fabricated (e.g.
    yfinance does not provide a live bid/ask; see
    apex.intraday.providers.yfinance_market_data).
    """
    ticker: str
    interval: BarInterval
    market_timestamp: pd.Timestamp
    received_timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None
    bid: float | None = None
    ask: float | None = None


@dataclass(frozen=True)
class Quote:
    """A point-in-time quote, distinct from a Bar (which covers a whole
    interval). `last`/`bid`/`ask` are None when unavailable -- never
    fabricated.
    """
    ticker: str
    market_timestamp: pd.Timestamp
    received_timestamp: pd.Timestamp
    last: float | None = None
    bid: float | None = None
    ask: float | None = None
