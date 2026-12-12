"""Benchmark-relative analysis (spec section 4, 31 'benchmark comparison')."""

import numpy as np
import pandas as pd
import pytest

from apex.performance.benchmark import benchmark_daily_close_from_bars, compare
from apex.performance.common import MetricConfig, MetricStatus, PerformanceConfig

CFG = PerformanceConfig(metrics=MetricConfig(min_obs_beta=5))
DATES = pd.bdate_range("2024-06-10", periods=8)


def _close(returns, base=100.0, start_before=True):
    """Benchmark closes whose day-over-day returns are `returns` on DATES[:n].
    start_before=True adds a base close on the business day before DATES[0]; False puts the base ON DATES[0]."""
    vals = [base]
    for r in returns[: len(returns) if start_before else len(returns) - 1]:
        vals.append(vals[-1] * (1 + r))
    days = ([DATES[0] - pd.offsets.BDay(1)] if start_before else []) + list(DATES[: len(vals) - (1 if start_before else 0)])
    return pd.Series(vals, index=pd.DatetimeIndex(days))


def test_beta_correlation_and_returns_for_a_levered_portfolio():
    b = np.array([0.01, -0.02, 0.015, 0.005, -0.01, 0.02, -0.005, 0.01])
    p = pd.Series(2 * b, index=DATES)  # portfolio is exactly 2x the benchmark each day
    res = compare("SPY", p, _close(b), CFG)
    assert res.aligned_days == 8 and res.coverage == 1.0
    assert res.metrics["beta"].value == pytest.approx(2.0) and res.metrics["correlation"].value == pytest.approx(1.0)
    bench_total = float(np.prod(1 + b) - 1)
    port_total = float(np.prod(1 + 2 * b) - 1)
    assert res.metrics["benchmark_return"].value == pytest.approx(bench_total)
    assert res.metrics["portfolio_return"].value == pytest.approx(port_total)
    assert res.metrics["excess_return"].value == pytest.approx(port_total - bench_total)
    assert res.metrics["relative_return"].value == pytest.approx((1 + port_total) / (1 + bench_total) - 1)
    assert res.metrics["tracking_difference"].value == pytest.approx(b.mean())
    assert res.metrics["tracking_error"].value == pytest.approx(b.std(ddof=1) * np.sqrt(252))


def test_alpha_is_not_produced_and_the_note_says_so():
    b = np.array([0.01] * 6)
    res = compare("SPY", pd.Series(b, index=DATES[:6]), _close(b), CFG)
    assert "alpha" not in res.metrics and "not computed" in res.note.lower()


def test_insufficient_overlap_gives_insufficient_data_for_beta_but_not_for_returns():
    b = np.array([0.01, -0.01, 0.02])
    res = compare("SPY", pd.Series(b, index=DATES[:3]), _close(b), CFG)
    assert res.metrics["beta"].status == MetricStatus.INSUFFICIENT_DATA and res.metrics["beta"].value is None
    assert res.metrics["correlation"].value is None and res.metrics["tracking_error"].value is None
    assert res.metrics["benchmark_return"].available


def test_missing_benchmark_days_are_excluded_never_forward_filled():
    b = np.array([0.01, -0.01, 0.02, 0.01, -0.02, 0.01, 0.0, 0.01])
    closes = _close(b).drop(DATES[3])  # no benchmark close on one day
    res = compare("SPY", pd.Series(b, index=DATES), closes, CFG)
    # the two intervals touching the missing close (ending on day 3 and starting on day 3) are omitted -- a 2-day
    # benchmark return is never compared against a 1-day portfolio return
    assert res.aligned_days == 6 and res.coverage == 6 / 8


def test_first_portfolio_day_without_a_prior_benchmark_close_is_excluded():
    b = np.array([0.01, 0.02, -0.01, 0.01, 0.0, 0.01])
    closes = _close(b, start_before=False).iloc[:6]  # benchmark history starts ON the first portfolio day
    res = compare("SPY", pd.Series(b, index=DATES[:6]), closes, CFG)
    assert res.aligned_days == 5


@pytest.mark.parametrize("closes", [None, pd.Series(dtype=float), pd.Series([100.0], index=[DATES[0]])])
def test_no_benchmark_data_is_unavailable_not_zero(closes):
    res = compare("SPY", pd.Series([0.01, 0.02], index=DATES[:2]), closes, CFG)
    assert res.aligned_days == 0 and res.coverage is None
    assert all(m.status == MetricStatus.UNAVAILABLE and m.value is None for m in res.metrics.values())


def test_disjoint_dates_are_unavailable():
    res = compare("SPY", pd.Series([0.01, 0.02], index=DATES[:2]), pd.Series([100.0, 101.0, 102.0], index=pd.bdate_range("2023-01-02", periods=3)), CFG)
    assert res.aligned_days == 0 and res.metrics["beta"].status == MetricStatus.UNAVAILABLE


def test_zero_variance_benchmark_makes_beta_undefined():
    p = pd.Series([0.01, -0.01, 0.02, 0.01, 0.0, 0.01], index=DATES[:6])
    closes = pd.Series([100.0] * 7, index=pd.bdate_range(end=DATES[5], periods=7))
    assert compare("SPY", p, closes, CFG).metrics["beta"].status == MetricStatus.UNDEFINED


def test_extensible_to_other_benchmarks_by_name():
    b = np.array([0.01, -0.01, 0.02, 0.0, 0.01, 0.01])
    res = compare("QQQ", pd.Series(b, index=DATES[:6]), _close(b), CFG)
    assert res.name == "QQQ" and res.metrics["beta"].value == pytest.approx(1.0)


def test_daily_close_from_intraday_bars_uses_market_local_day_and_last_bar():
    bars = pd.DataFrame({
        "market_timestamp": ["2024-06-10T13:35:00+00:00", "2024-06-10T19:55:00+00:00", "2024-06-11T02:00:00+00:00", "2024-06-11T19:55:00+00:00"],
        "close": [500.0, 502.0, 503.0, 505.0],
    })
    s = benchmark_daily_close_from_bars(bars, "America/New_York")
    # 02:00Z on Jun 11 is 22:00 local on Jun 10 -> counts toward Jun 10 (it is the LAST bar of that local day)
    assert s.to_dict() == {pd.Timestamp("2024-06-10"): 503.0, pd.Timestamp("2024-06-11"): 505.0}
    assert benchmark_daily_close_from_bars(pd.DataFrame(), "America/New_York").empty
