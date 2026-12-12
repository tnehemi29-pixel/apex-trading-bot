import pandas as pd
import pytest

from apex.data.validation.checks import DataIntegrityError, validate_ohlcv, validate_or_raise


def test_good_data_passes(good_ohlcv):
    report = validate_ohlcv(good_ohlcv, ticker="TEST")
    assert report.ok
    assert report.errors == []


def test_missing_columns_is_rejected(good_ohlcv):
    bad = good_ohlcv.drop(columns=["volume"])
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert "missing required columns" in report.errors[0]


def test_duplicate_timestamps_rejected(good_ohlcv):
    bad = pd.concat([good_ohlcv, good_ohlcv.iloc[[0]]])
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert any("duplicate" in e for e in report.errors)


def test_non_chronological_rejected(good_ohlcv):
    bad = good_ohlcv.iloc[::-1]
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert any("chronological" in e for e in report.errors)


def test_missing_values_rejected(good_ohlcv):
    bad = good_ohlcv.copy()
    bad.iloc[5, bad.columns.get_loc("close")] = float("nan")
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert any("missing values" in e for e in report.errors)


def test_floating_point_jitter_on_equal_high_close_is_not_rejected(good_ohlcv):
    """Regression test for a real bug found against live SPY data: yfinance's
    adjustment arithmetic can make `high` a ~1e-10 hair below `close` on a bar
    where they're supposed to be exactly equal (closed at the high). That must
    not be flagged as an impossible bar.
    """
    ok = good_ohlcv.copy()
    close_val = ok.iloc[15]["close"]
    ok.iloc[15, ok.columns.get_loc("high")] = close_val - 1e-10
    report = validate_ohlcv(ok, ticker="TEST")
    assert report.ok
    assert not any("impossible OHLC" in e for e in report.errors)


def test_genuinely_impossible_ohlc_is_still_rejected(good_ohlcv):
    bad = good_ohlcv.copy()
    close_val = bad.iloc[15]["close"]
    bad.iloc[15, bad.columns.get_loc("high")] = close_val * 0.9  # high meaningfully below close, not jitter
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert any("impossible OHLC" in e for e in report.errors)


def test_impossible_ohlc_rejected(good_ohlcv):
    bad = good_ohlcv.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad.iloc[10]["low"] - 1  # high < low
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert any("impossible OHLC" in e for e in report.errors)


def test_negative_volume_rejected(good_ohlcv):
    bad = good_ohlcv.copy()
    bad.iloc[3, bad.columns.get_loc("volume")] = -100
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert any("negative volume" in e for e in report.errors)


def test_non_positive_price_rejected(good_ohlcv):
    bad = good_ohlcv.copy()
    bad.iloc[7, bad.columns.get_loc("open")] = 0
    report = validate_ohlcv(bad, ticker="TEST")
    assert not report.ok
    assert any("non-positive price" in e for e in report.errors)


def test_extreme_move_is_warning_not_error(good_ohlcv):
    ok = good_ohlcv.copy()
    new_close = ok.iloc[19]["close"] * 2.0  # +100% day
    row = ok.columns.get_loc
    ok.iloc[20, row("close")] = new_close
    ok.iloc[20, row("high")] = max(ok.iloc[20]["high"], new_close)  # keep OHLC internally consistent
    report = validate_ohlcv(ok, ticker="TEST")
    assert report.ok  # still passes...
    assert any("single-day move" in w for w in report.warnings)  # ...but flagged


def test_validate_or_raise_raises_on_bad_data(good_ohlcv):
    bad = good_ohlcv.copy()
    bad.iloc[0, bad.columns.get_loc("volume")] = -1
    with pytest.raises(DataIntegrityError):
        validate_or_raise(bad, ticker="TEST")


def test_validate_or_raise_passes_through_good_data(good_ohlcv):
    report = validate_or_raise(good_ohlcv, ticker="TEST")
    assert report.ok
