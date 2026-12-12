import numpy as np
import pandas as pd
import pytest

from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.research.backtest import net_strategy_returns, walk_forward_backtest


def _model_factory():
    return EnsembleModel([MomentumModel(), MeanReversionModel()])


@pytest.fixture
def long_close() -> pd.Series:
    rng = np.random.default_rng(3)
    n = 900
    log_returns = rng.normal(0.0003, 0.012, n)
    close = 100 * np.exp(np.cumsum(log_returns))
    return pd.Series(close, index=pd.bdate_range("2018-01-01", periods=n))


def test_backtest_rejects_too_little_data():
    short_close = pd.Series(np.arange(100, 200, dtype=float))
    features = pd.DataFrame(index=short_close.index)
    with pytest.raises(ValueError):
        walk_forward_backtest(short_close, features, _model_factory, min_train_periods=95)


def test_backtest_runs_and_output_is_well_formed(long_close):
    features = pd.DataFrame(index=long_close.index)
    result = walk_forward_backtest(
        long_close, features, _model_factory, min_train_periods=300, retrain_every=50, cost_bps=5.0
    )
    oos_len = len(long_close) - 300
    assert len(result.strategy_returns) == oos_len
    assert len(result.benchmark_returns) == oos_len
    assert result.refit_count >= 1
    assert "sharpe" in result.strategy_metrics
    assert "sharpe" in result.benchmark_metrics
    assert set(result.contributions.columns) == {"momentum", "mean_reversion"}


def test_benchmark_matches_raw_buy_and_hold(long_close):
    features = pd.DataFrame(index=long_close.index)
    result = walk_forward_backtest(
        long_close, features, _model_factory, min_train_periods=300, retrain_every=50
    )
    expected_benchmark = long_close.pct_change().loc[result.benchmark_returns.index]
    pd.testing.assert_series_equal(result.benchmark_returns, expected_benchmark, check_names=False)


def test_no_lookahead_early_positions_unaffected_by_future_shock(long_close):
    features = pd.DataFrame(index=long_close.index)
    baseline = walk_forward_backtest(
        long_close, features, _model_factory, min_train_periods=300, retrain_every=50
    )

    shocked_close = long_close.copy()
    shocked_close.iloc[-1] *= 3.0  # huge shock to the very last day only
    shocked = walk_forward_backtest(
        shocked_close, features, _model_factory, min_train_periods=300, retrain_every=50
    )

    # everything except the last handful of rows (within one retrain cycle of
    # the end) must be identical, since it can't have seen the shocked tail
    cutoff = -60
    pd.testing.assert_series_equal(
        baseline.positions.iloc[:cutoff], shocked.positions.iloc[:cutoff]
    )
    pd.testing.assert_series_equal(
        baseline.strategy_returns.iloc[:cutoff], shocked.strategy_returns.iloc[:cutoff]
    )


def test_net_strategy_returns_known_values():
    positions = pd.Series([0.0, 1.0, 1.0, 0.0])
    asset_return = pd.Series([0.0, 0.02, -0.01, 0.03])
    out = net_strategy_returns(positions, asset_return, cost_bps=100.0)  # 1% per unit turnover
    # t=0: position.shift(1)=nan -> nan*0=nan, cost=|0-nan|->nan
    # t=1: pos[0]=0.0 earns asset_return[1]=0.02 -> 0*0.02=0.0; turnover=|1-0|=1 -> cost=0.01 -> 0.0-0.01=-0.01
    # t=2: pos[1]=1.0 earns asset_return[2]=-0.01 -> -0.01; turnover=|1-1|=0 -> cost=0 -> -0.01
    # t=3: pos[2]=1.0 earns asset_return[3]=0.03 -> 0.03; turnover=|0-1|=1 -> cost=0.01 -> 0.02
    assert out.iloc[1] == pytest.approx(-0.01)
    assert out.iloc[2] == pytest.approx(-0.01)
    assert out.iloc[3] == pytest.approx(0.02)


def test_net_strategy_returns_zero_cost_matches_naive_formula():
    positions = pd.Series([0.5, -0.5, 1.0])
    asset_return = pd.Series([0.01, -0.02, 0.005])
    out = net_strategy_returns(positions, asset_return, cost_bps=0.0)
    expected = positions.shift(1) * asset_return
    pd.testing.assert_series_equal(out, expected)


def test_insufficient_training_data_is_skipped_not_fatal():
    """When the earliest refit attempts don't have enough usable rows yet
    (Module 4's MIN_TRAIN_OBSERVATIONS), the backtest should skip that refit
    and stay flat rather than crashing -- and should recover once the
    expanding window has enough data.
    """
    rng = np.random.default_rng(9)
    n = 400
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))), index=pd.bdate_range("2020-01-01", periods=n))
    features = pd.DataFrame(index=close.index)

    # min_train_periods=65 leaves ~65-20-5=40 usable (indicator, forward_return)
    # rows on the very first refit -- below MIN_TRAIN_OBSERVATIONS=60 -> skipped.
    result = walk_forward_backtest(close, features, _model_factory, min_train_periods=65, retrain_every=10, cost_bps=5.0)

    assert result.skipped_refits > 0
    assert result.refit_count > 0  # later refits, with more data, should succeed
    assert (result.positions.iloc[:5] == 0.0).all()  # flat while no model is fitted yet


def test_transaction_costs_reduce_returns_relative_to_costless(long_close):
    features = pd.DataFrame(index=long_close.index)
    cheap = walk_forward_backtest(
        long_close, features, _model_factory, min_train_periods=300, retrain_every=50, cost_bps=0.0
    )
    expensive = walk_forward_backtest(
        long_close, features, _model_factory, min_train_periods=300, retrain_every=50, cost_bps=500.0
    )
    # same positions (cost doesn't affect the signal), but costly version must
    # never outperform the costless one on average whenever turnover is nonzero
    assert expensive.strategy_returns.sum() <= cheap.strategy_returns.sum()
