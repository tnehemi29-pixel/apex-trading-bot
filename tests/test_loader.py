import pandas as pd
import pytest

from apex.data.loader import load_ohlcv
from apex.data.providers.base import DataProvider
from apex.data.validation.checks import DataIntegrityError


class FakeProvider(DataProvider):
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def get_ohlcv(self, ticker, start, end, interval="1d"):
        return self._df


def test_load_ohlcv_returns_data_and_clean_report(good_ohlcv):
    df, report = load_ohlcv(FakeProvider(good_ohlcv), "TEST", "2020-01-01", "2020-12-31")
    assert df.equals(good_ohlcv)
    assert report.ok
    assert report.errors == []


def test_load_ohlcv_raises_on_bad_data(good_ohlcv):
    bad = good_ohlcv.copy()
    bad.iloc[0, bad.columns.get_loc("volume")] = -1
    with pytest.raises(DataIntegrityError):
        load_ohlcv(FakeProvider(bad), "TEST", "2020-01-01", "2020-12-31")


def test_load_ohlcv_surfaces_warnings_on_otherwise_good_data(good_ohlcv):
    ok = good_ohlcv.copy()
    new_close = ok.iloc[19]["close"] * 2.0
    ok.iloc[20, ok.columns.get_loc("close")] = new_close
    ok.iloc[20, ok.columns.get_loc("high")] = max(ok.iloc[20]["high"], new_close)
    df, report = load_ohlcv(FakeProvider(ok), "TEST", "2020-01-01", "2020-12-31")
    assert report.ok
    assert any("single-day move" in w for w in report.warnings)
