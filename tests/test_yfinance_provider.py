from unittest.mock import patch

import pandas as pd
import pytest

from apex.data.providers.yfinance_provider import YFinanceProvider


def _single_level_frame() -> pd.DataFrame:
    dates = pd.date_range("2021-01-04", periods=3, freq="D", tz="UTC")  # deliberately unsorted + tz-aware below
    df = pd.DataFrame(
        {
            "Open": [100.0, 102.0, 101.0],
            "High": [101.0, 103.0, 102.0],
            "Low": [99.0, 101.0, 100.0],
            "Close": [100.5, 102.5, 101.5],
            "Volume": [1000, 1100, 1200],
        },
        index=dates,
    )
    return df.iloc[[2, 0, 1]]  # shuffled, out of chronological order


def test_get_ohlcv_single_level_columns_normalized():
    with patch("apex.data.providers.yfinance_provider.yf.download", return_value=_single_level_frame()):
        df = YFinanceProvider().get_ohlcv("TEST", "2021-01-01", "2021-01-10")

    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing
    assert df.index.tz is None  # tz stripped
    assert df.iloc[0]["close"] == 100.5  # earliest date first despite shuffled input


def test_get_ohlcv_multiindex_ticker_level_extracted():
    dates = pd.date_range("2021-01-01", periods=2, freq="D")
    columns = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["MSFT"]])
    df = pd.DataFrame([[1, 2, 0.5, 1.5, 100], [2, 3, 1.5, 2.5, 200]], index=dates, columns=columns)

    with patch("apex.data.providers.yfinance_provider.yf.download", return_value=df):
        out = YFinanceProvider().get_ohlcv("MSFT", "2021-01-01", "2021-01-10")

    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert len(out) == 2


def test_get_ohlcv_empty_response_raises():
    with patch("apex.data.providers.yfinance_provider.yf.download", return_value=pd.DataFrame()):
        with pytest.raises(ValueError):
            YFinanceProvider().get_ohlcv("BADTICKER", "2021-01-01", "2021-01-10")


def test_get_ohlcv_none_response_raises():
    with patch("apex.data.providers.yfinance_provider.yf.download", return_value=None):
        with pytest.raises(ValueError):
            YFinanceProvider().get_ohlcv("BADTICKER", "2021-01-01", "2021-01-10")
