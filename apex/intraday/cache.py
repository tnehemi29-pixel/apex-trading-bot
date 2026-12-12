"""In-memory cache of the most recent intraday data per ticker (Phase 2,
spec section 8). Exists so the data engine only ever asks a provider for
bars newer than `BarCache.last_timestamp(ticker)`, instead of re-fetching
a full historical dataset every poll cycle.
"""

from __future__ import annotations

from collections import deque

import pandas as pd

from apex.intraday.bar import Bar, Quote

DEFAULT_MAX_HISTORY = 500


class BarCache:
    def __init__(self, max_history: int = DEFAULT_MAX_HISTORY) -> None:
        self._max_history = max_history
        self._bars: dict[str, deque] = {}
        self._quotes: dict[str, Quote] = {}
        self._last_update: dict[str, pd.Timestamp] = {}

    def add_bar(self, bar: Bar) -> bool:
        """Appends `bar` unless it duplicates the most recently cached bar
        for this ticker (by market_timestamp). Returns whether it was
        actually added -- a duplicate is a no-op, not an error, since the
        same market_timestamp can legitimately be re-fetched on overlapping
        polls.
        """
        history = self._bars.setdefault(bar.ticker, deque(maxlen=self._max_history))
        if history and history[-1].market_timestamp == bar.market_timestamp:
            return False
        history.append(bar)
        self._last_update[bar.ticker] = bar.received_timestamp
        return True

    def latest_bar(self, ticker: str) -> Bar | None:
        history = self._bars.get(ticker)
        return history[-1] if history else None

    def history(self, ticker: str, n: int | None = None) -> list[Bar]:
        history = self._bars.get(ticker)
        if not history:
            return []
        bars = list(history)
        return bars[-n:] if n is not None else bars

    def last_timestamp(self, ticker: str) -> pd.Timestamp | None:
        bar = self.latest_bar(ticker)
        return bar.market_timestamp if bar else None

    def set_quote(self, quote: Quote) -> None:
        self._quotes[quote.ticker] = quote
        self._last_update[quote.ticker] = quote.received_timestamp

    def latest_quote(self, ticker: str) -> Quote | None:
        return self._quotes.get(ticker)

    def last_update(self, ticker: str) -> pd.Timestamp | None:
        return self._last_update.get(ticker)
