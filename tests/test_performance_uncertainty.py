"""Bootstrap confidence intervals (spec section 14): determinism,
sufficiency, labeling."""

import numpy as np
import pandas as pd
import pytest

from apex.performance.common import MetricConfig, MetricStatus, PerformanceConfig
from apex.performance.uncertainty import LABEL, bootstrap_daily, bootstrap_trades, derived_seed, uncertainty_suite

CFG = PerformanceConfig(metrics=MetricConfig(min_trades_bootstrap=10, min_obs_risk_adjusted=30), bootstrap_resamples=300, bootstrap_seed=7)
RNG = np.random.default_rng(0)
TRADES = pd.Series(RNG.normal(0.002, 0.01, 60))
DAILY = pd.Series(RNG.normal(0.0008, 0.006, 80))


def _mean(s):
    return float(s.mean())


def test_same_inputs_and_seed_give_identical_intervals():
    a = bootstrap_trades("mean_trade_return", TRADES, _mean, CFG)
    b = bootstrap_trades("mean_trade_return", TRADES, _mean, CFG)
    assert (a.lower, a.upper, a.seed) == (b.lower, b.upper, b.seed)


def test_different_base_seed_changes_the_interval():
    other = PerformanceConfig(metrics=CFG.metrics, bootstrap_resamples=300, bootstrap_seed=8)
    a, b = bootstrap_trades("m", TRADES, _mean, CFG), bootstrap_trades("m", TRADES, _mean, other)
    assert (a.lower, a.upper) != (b.lower, b.upper)


def test_seeds_are_metric_specific_but_stable():
    assert derived_seed(7, "a") != derived_seed(7, "b") and derived_seed(7, "a") == derived_seed(7, "a")


def test_interval_brackets_the_estimate_and_is_labeled_a_statistical_estimate():
    ci = bootstrap_trades("mean_trade_return", TRADES, _mean, CFG)
    assert ci.status == MetricStatus.OK and ci.lower < ci.estimate < ci.upper
    assert ci.estimate == pytest.approx(TRADES.mean()) and ci.confidence == 0.95 and ci.n_resamples == 300
    assert "Not proof of future profitability" in ci.label == LABEL or "not proof of future profitability" in ci.label.lower()


def test_interval_width_shrinks_with_more_data():
    small = bootstrap_trades("m", TRADES.iloc[:15], _mean, CFG)
    large = bootstrap_trades("m", pd.Series(np.tile(TRADES.to_numpy(), 20)), _mean, CFG)
    assert (large.upper - large.lower) < (small.upper - small.lower)


def test_sparse_trades_are_insufficient_with_no_interval():
    ci = bootstrap_trades("mean_trade_return", TRADES.iloc[:5], _mean, CFG)
    assert ci.status == MetricStatus.INSUFFICIENT_DATA and ci.lower is None and ci.upper is None and ci.estimate is None and ci.observation_count == 5


def test_sparse_daily_series_is_insufficient_for_sharpe_and_cumulative_return():
    suite = uncertainty_suite(TRADES, DAILY.iloc[:10], CFG)
    assert suite["sharpe_ratio"].status == MetricStatus.INSUFFICIENT_DATA and suite["cumulative_return"].status == MetricStatus.INSUFFICIENT_DATA
    assert suite["mean_trade_return"].status == MetricStatus.OK


def test_daily_block_bootstrap_documents_block_length_and_brackets_estimate():
    ci = bootstrap_daily("cumulative_return", DAILY, lambda s: float((1 + s).prod() - 1), CFG)
    assert ci.status == MetricStatus.OK and "block length 5" in ci.method  # ceil(80 ** (1/3)) = 5
    assert ci.lower < ci.estimate < ci.upper


def test_suite_contains_the_required_intervals():
    suite = uncertainty_suite(TRADES, DAILY, CFG)
    assert set(suite) >= {"mean_trade_return", "win_rate", "sharpe_ratio", "cumulative_return"}
    assert all(0 <= suite["win_rate"].lower <= suite["win_rate"].upper <= 1 for _ in [0])
    assert suite["sharpe_ratio"].status == MetricStatus.OK


def test_undefined_statistic_in_most_resamples_is_reported_undefined():
    ci = bootstrap_trades("profit_factor", pd.Series([1.0] * 20), lambda s: None, CFG)
    assert ci.status in (MetricStatus.UNDEFINED, MetricStatus.INSUFFICIENT_DATA) and ci.lower is None
