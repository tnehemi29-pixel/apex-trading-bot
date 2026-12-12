import numpy as np
import pandas as pd
import pytest

from apex.models.linear_alpha import InsufficientTrainingDataError
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel


@pytest.fixture
def trending_close() -> pd.Series:
    rng = np.random.default_rng(7)
    n = 400
    log_returns = rng.normal(0.0015, 0.008, n)  # persistent positive drift -> momentum should find signal
    close = 100 * np.exp(np.cumsum(log_returns))
    return pd.Series(close, index=pd.bdate_range("2020-01-01", periods=n))


@pytest.fixture
def mean_reverting_close() -> pd.Series:
    rng = np.random.default_rng(8)
    n = 400
    # Ornstein-Uhlenbeck-ish process: pulls back toward a rolling mean
    level = 100.0
    prices = [level]
    for _ in range(n - 1):
        level += -0.15 * (level - 100.0) + rng.normal(0, 1.5)
        prices.append(level)
    return pd.Series(prices, index=pd.bdate_range("2020-01-01", periods=n))


def test_momentum_predict_before_fit_raises(trending_close):
    model = MomentumModel()
    with pytest.raises(RuntimeError):
        model.predict(pd.DataFrame(), trending_close)


def test_momentum_insufficient_data_raises():
    tiny_close = pd.Series(np.arange(100, 110, dtype=float))
    model = MomentumModel()
    with pytest.raises(InsufficientTrainingDataError):
        model.fit(pd.DataFrame(), tiny_close)


def test_momentum_recovers_positive_slope_on_trending_data(trending_close):
    model = MomentumModel(lookback=20, horizon=5).fit(pd.DataFrame(), trending_close)
    assert model._slope > 0  # persistent uptrend -> momentum should predict continuation


def test_momentum_output_shapes_and_bounds(trending_close):
    model = MomentumModel().fit(pd.DataFrame(), trending_close)
    out = model.predict(pd.DataFrame(), trending_close)
    assert len(out.expected_return) == len(trending_close)
    valid = out.probability_positive.dropna()
    assert (valid >= 0).all() and (valid <= 1).all()
    valid_conf = out.confidence.dropna()
    assert (valid_conf >= 0).all() and (valid_conf < 1).all()


def test_mean_reversion_output_bounds(mean_reverting_close):
    model = MeanReversionModel().fit(pd.DataFrame(), mean_reverting_close)
    out = model.predict(pd.DataFrame(), mean_reverting_close)
    valid = out.probability_positive.dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_training_precision_positive_after_fit(trending_close):
    model = MomentumModel().fit(pd.DataFrame(), trending_close)
    assert model.training_precision() > 0


def test_training_precision_none_before_fit():
    model = MomentumModel()
    assert model.training_precision() is None
