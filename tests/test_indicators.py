import numpy as np
import pandas as pd

from apex.features import indicators as ind


def test_sma_matches_manual_mean():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    out = ind.sma(s, 3)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == 2.0  # mean(1,2,3)
    assert out.iloc[4] == 4.0  # mean(3,4,5)


def test_rsi_bounded_0_100(good_ohlcv):
    out = ind.rsi(good_ohlcv["close"], 14).dropna()
    assert (out >= 0).all() and (out <= 100).all()


def test_rsi_extreme_when_monotonic():
    up_only = pd.Series(np.arange(1, 50, dtype=float))
    out = ind.rsi(up_only, 14).dropna()
    assert (out > 95).all()  # pure uptrend -> RSI near 100


def test_stochastic_bounded_0_100(good_ohlcv):
    out = ind.stochastic(good_ohlcv["high"], good_ohlcv["low"], good_ohlcv["close"])
    k = out["stoch_k"].dropna()
    assert (k >= -1e-9).all() and (k <= 100 + 1e-9).all()


def test_atr_non_negative(good_ohlcv):
    out = ind.atr(good_ohlcv["high"], good_ohlcv["low"], good_ohlcv["close"]).dropna()
    assert (out >= 0).all()


def test_historical_volatility_non_negative(good_ohlcv):
    out = ind.historical_volatility(good_ohlcv["close"]).dropna()
    assert (out >= 0).all()


def test_parkinson_and_garman_klass_non_negative(good_ohlcv):
    pk = ind.parkinson_volatility(good_ohlcv["high"], good_ohlcv["low"]).dropna()
    gk = ind.garman_klass_volatility(
        good_ohlcv["open"], good_ohlcv["high"], good_ohlcv["low"], good_ohlcv["close"]
    ).dropna()
    assert (pk >= 0).all()
    assert (gk >= 0).all()


def test_obv_known_sequence():
    close = pd.Series([10, 11, 10, 12])
    volume = pd.Series([100, 200, 150, 300])
    out = ind.obv(close, volume)
    # day0: sign(nan)->0 contributes 0; day1: +200; day2: -150; day3: +300
    assert list(out) == [0, 200, 50, 350]


def test_relative_volume_is_one_on_flat_volume():
    volume = pd.Series([100.0] * 30)
    out = ind.relative_volume(volume, window=20).dropna()
    assert np.allclose(out, 1.0)


def test_mfi_bounded_0_100(good_ohlcv):
    out = ind.money_flow_index(
        good_ohlcv["high"], good_ohlcv["low"], good_ohlcv["close"], good_ohlcv["volume"]
    ).dropna()
    assert (out >= 0).all() and (out <= 100).all()


def test_returns_over_matches_pct_change(good_ohlcv):
    out = ind.returns_over(good_ohlcv["close"], 5)
    expected = good_ohlcv["close"].pct_change(5)
    pd.testing.assert_series_equal(out, expected)
