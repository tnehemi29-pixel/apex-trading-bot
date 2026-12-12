import numpy as np
import pandas as pd
import pytest


def _make_ohlcv(n: int, seed: int, drift: float, vol: float, start_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(log_returns))
    open_ = np.roll(close, 1)
    open_[0] = start_price
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    volume = rng.integers(1_000_000, 5_000_000, n)
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates
    )


@pytest.fixture
def good_ohlcv() -> pd.DataFrame:
    return _make_ohlcv(300, seed=1, drift=0.0005, vol=0.01)


@pytest.fixture
def two_regime_ohlcv() -> pd.DataFrame:
    """~2.5 years of daily data split into a calm-bull segment and a
    volatile-bear segment, so regime detection has an actual pattern to find.
    """
    bull = _make_ohlcv(400, seed=42, drift=0.0008, vol=0.006, start_price=100.0)
    bear_start = bull["close"].iloc[-1]
    bear = _make_ohlcv(300, seed=43, drift=-0.0012, vol=0.022, start_price=bear_start)
    bear.index = pd.bdate_range(bull.index[-1] + pd.Timedelta(days=1), periods=len(bear))
    return pd.concat([bull, bear])
