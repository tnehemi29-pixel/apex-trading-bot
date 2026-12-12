"""Tests for apex.intraday.store (CSV-backed persistence + dedup)."""

import pandas as pd

from apex.intraday.bar import Bar, BarInterval
from apex.intraday.store import append_bars, last_bar_timestamp, load_bars

TICKER = "SPY"
INTERVAL = BarInterval.FIVE_MINUTES


def _bar(minute_offset: int) -> Bar:
    market_ts = pd.Timestamp("2024-06-10 09:30:00", tz="America/New_York") + pd.Timedelta(minutes=minute_offset)
    return Bar(
        ticker=TICKER, interval=INTERVAL,
        market_timestamp=market_ts, received_timestamp=market_ts + pd.Timedelta(seconds=1),
        open=100.0, high=101.0, low=99.0, close=100.5, volume=1000.0,
    )


def test_append_and_load_round_trip(tmp_path):
    path = tmp_path / "bars.csv"
    written = append_bars(path, [_bar(0), _bar(5)])
    assert written == 2

    df = load_bars(path)
    assert len(df) == 2
    assert list(df["ticker"]) == [TICKER, TICKER]


def test_append_deduplicates_across_calls(tmp_path):
    path = tmp_path / "bars.csv"
    append_bars(path, [_bar(0), _bar(5)])
    written = append_bars(path, [_bar(5), _bar(10)])  # bar(5) overlaps the previous call

    assert written == 1  # only bar(10) is new
    df = load_bars(path)
    assert len(df) == 3


def test_last_bar_timestamp_returns_max_for_ticker_and_interval(tmp_path):
    path = tmp_path / "bars.csv"
    append_bars(path, [_bar(0), _bar(5), _bar(10)])
    assert last_bar_timestamp(path, TICKER, INTERVAL) == _bar(10).market_timestamp


def test_last_bar_timestamp_none_when_store_empty(tmp_path):
    path = tmp_path / "bars.csv"
    assert last_bar_timestamp(path, TICKER, INTERVAL) is None


def test_last_bar_timestamp_scoped_to_ticker_and_interval(tmp_path):
    path = tmp_path / "bars.csv"
    other_ticker_bar = Bar(**{**_bar(0).__dict__, "ticker": "IWM"})
    append_bars(path, [_bar(0), other_ticker_bar])
    assert last_bar_timestamp(path, "IWM", INTERVAL) == other_ticker_bar.market_timestamp
    assert last_bar_timestamp(path, TICKER, INTERVAL) == _bar(0).market_timestamp
