"""Tests for apex.intraday.freshness."""

import pandas as pd

from apex.intraday.bar import BarInterval
from apex.intraday.freshness import data_age, is_stale

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def test_fresh_five_minute_bar_is_not_stale():
    market_ts = NOW - pd.Timedelta(minutes=3)
    assert not is_stale(market_ts, NOW, BarInterval.FIVE_MINUTES)


def test_stale_five_minute_bar_is_flagged():
    # default multiplier is 3x -- >15 minutes old
    market_ts = NOW - pd.Timedelta(minutes=20)
    assert is_stale(market_ts, NOW, BarInterval.FIVE_MINUTES)


def test_same_absolute_age_is_stale_for_one_minute_but_not_hourly():
    market_ts = NOW - pd.Timedelta(minutes=10)
    assert is_stale(market_ts, NOW, BarInterval.ONE_MINUTE)
    assert not is_stale(market_ts, NOW, BarInterval.HOURLY)


def test_data_age_is_the_raw_timedelta():
    market_ts = NOW - pd.Timedelta(minutes=7)
    assert data_age(market_ts, NOW) == pd.Timedelta(minutes=7).to_pytimedelta()


def test_custom_multiplier_is_respected():
    market_ts = NOW - pd.Timedelta(minutes=6)
    assert not is_stale(market_ts, NOW, BarInterval.FIVE_MINUTES, multiplier=5.0)
    assert is_stale(market_ts, NOW, BarInterval.FIVE_MINUTES, multiplier=1.0)
