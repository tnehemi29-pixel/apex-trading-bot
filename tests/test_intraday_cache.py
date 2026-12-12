"""Tests for apex.intraday.cache.BarCache."""

import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.cache import BarCache

TICKER = "SPY"


def _bar(minute_offset: int, close=100.0) -> Bar:
    market_ts = pd.Timestamp("2024-06-10 09:30:00", tz="America/New_York") + pd.Timedelta(minutes=minute_offset)
    return Bar(
        ticker=TICKER, interval=BarInterval.FIVE_MINUTES,
        market_timestamp=market_ts, received_timestamp=market_ts + pd.Timedelta(seconds=1),
        open=close, high=close, low=close, close=close, volume=1000.0,
    )


def test_add_bar_and_read_back_latest():
    cache = BarCache()
    cache.add_bar(_bar(0))
    cache.add_bar(_bar(5))
    latest = cache.latest_bar(TICKER)
    assert latest.market_timestamp == _bar(5).market_timestamp


def test_duplicate_bar_is_not_added_and_reports_false():
    cache = BarCache()
    cache.add_bar(_bar(0))
    added = cache.add_bar(_bar(0))
    assert added is False
    assert len(cache.history(TICKER)) == 1


def test_history_respects_max_history_bound():
    cache = BarCache(max_history=3)
    for i in range(5):
        cache.add_bar(_bar(i * 5))
    history = cache.history(TICKER)
    assert len(history) == 3
    assert history[-1].market_timestamp == _bar(4 * 5).market_timestamp


def test_history_n_returns_most_recent_n():
    cache = BarCache()
    for i in range(5):
        cache.add_bar(_bar(i * 5))
    assert len(cache.history(TICKER, n=2)) == 2


def test_unknown_ticker_returns_empty_or_none():
    cache = BarCache()
    assert cache.latest_bar("UNKNOWN") is None
    assert cache.history("UNKNOWN") == []
    assert cache.last_timestamp("UNKNOWN") is None


def test_quote_round_trip():
    cache = BarCache()
    quote = Quote(ticker=TICKER, market_timestamp=pd.Timestamp.now(tz="UTC"),
                  received_timestamp=pd.Timestamp.now(tz="UTC"), last=101.0)
    cache.set_quote(quote)
    assert cache.latest_quote(TICKER).last == 101.0
