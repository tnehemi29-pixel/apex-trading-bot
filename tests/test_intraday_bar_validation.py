"""Tests for apex.intraday.validation.validate_bars."""

import pandas as pd

from apex.intraday.bar import Bar, BarInterval
from apex.intraday.validation import validate_bars

TICKER = "SPY"
INTERVAL = BarInterval.FIVE_MINUTES


def _bar(minute_offset: int, o=100.0, h=101.0, l=99.0, c=100.5, v=1000.0, base="2024-06-10 09:30:00") -> Bar:
    market_ts = pd.Timestamp(base, tz="America/New_York") + pd.Timedelta(minutes=minute_offset)
    return Bar(
        ticker=TICKER, interval=INTERVAL,
        market_timestamp=market_ts, received_timestamp=market_ts + pd.Timedelta(seconds=2),
        open=o, high=h, low=l, close=c, volume=v,
    )


def test_normal_bar_sequence_is_valid():
    bars = [_bar(0), _bar(5), _bar(10)]
    result = validate_bars(bars)
    assert result.valid
    assert result.errors == []


def test_duplicate_timestamp_is_an_error():
    bars = [_bar(0), _bar(0)]
    result = validate_bars(bars)
    assert not result.valid
    assert any("duplicate" in e for e in result.errors)


def test_out_of_order_bars_is_an_error():
    bars = [_bar(10), _bar(0)]
    result = validate_bars(bars)
    assert not result.valid
    assert any("out-of-order" in e for e in result.errors)


def test_missing_bar_gap_is_a_warning_not_an_error():
    # 5-minute interval but a 20-minute gap between consecutive bars --
    # 3 bars silently missing.
    bars = [_bar(0), _bar(20)]
    result = validate_bars(bars)
    assert result.valid  # a gap is suspicious, not proof of corrupt data
    assert any("gap" in w for w in result.warnings)


def test_high_below_low_is_an_error():
    bars = [_bar(0, h=98.0, l=99.0)]
    result = validate_bars(bars)
    assert not result.valid
    assert any("high" in e and "low" in e for e in result.errors)


def test_open_outside_high_low_range_is_an_error():
    bars = [_bar(0, o=105.0, h=101.0, l=99.0)]
    result = validate_bars(bars)
    assert not result.valid


def test_negative_price_is_an_error():
    bars = [_bar(0, o=-1.0)]
    result = validate_bars(bars)
    assert not result.valid
    assert any("negative" in e for e in result.errors)


def test_negative_volume_is_an_error():
    bars = [_bar(0, v=-10.0)]
    result = validate_bars(bars)
    assert not result.valid


def test_bid_greater_than_ask_is_an_error():
    bar = _bar(0)
    bad_bar = Bar(**{**bar.__dict__, "bid": 101.0, "ask": 100.0})
    result = validate_bars([bad_bar])
    assert not result.valid
    assert any("bid" in e and "ask" in e for e in result.errors)


def test_empty_batch_is_valid():
    result = validate_bars([])
    assert result.valid
