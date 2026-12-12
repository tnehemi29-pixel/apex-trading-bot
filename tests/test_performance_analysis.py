"""Trade distribution, concentration and stability analyses
(spec sections 15-17, 31 'Time periods')."""

import numpy as np
import pandas as pd
import pytest

from apex.performance import analysis
from apex.performance.common import MetricConfig, MetricStatus, PerformanceConfig
from apex.performance.equity_series import build_equity_series
from tests.perf_frames import LOW_CFG, daily_states, evaluate, golden_frames

CFG = PerformanceConfig(metrics=MetricConfig(min_trades_distribution=10))


# ------------------------------------------------------------ distribution
def test_distribution_hand_values():
    v = pd.Series(np.arange(1, 11, dtype=float))  # 1..10
    d = analysis.trade_distribution(v, "ALL", CFG, "net P&L $").stats
    assert d["mean"].value == pytest.approx(5.5) and d["median"].value == pytest.approx(5.5)
    assert d["std"].value == pytest.approx(v.std(ddof=1)) and d["skewness"].value == pytest.approx(0.0, abs=1e-12)
    for q, exp in ((10, 1.9), (25, 3.25), (50, 5.5), (75, 7.75), (90, 9.1)):
        assert d[f"p{q}"].value == pytest.approx(exp)
    assert d["min"].value == 1 and d["max"].value == 10


def test_distribution_skew_sign_shows_dependence_on_a_few_big_winners():
    v = pd.Series([1.0] * 9 + [100.0])
    assert analysis.trade_distribution(v, "x", CFG, "u").stats["skewness"].value > 2


def test_distribution_is_insufficient_below_minimum_trades():
    d = analysis.trade_distribution(pd.Series([1.0, 2.0, 3.0]), "x", CFG, "u")
    assert d.trade_count == 3 and all(r.status == MetricStatus.INSUFFICIENT_DATA and r.value is None for r in d.stats.values())


def test_distribution_zero_variance_skew_is_undefined():
    assert analysis.trade_distribution(pd.Series([2.0] * 10), "x", CFG, "u").stats["skewness"].status == MetricStatus.UNDEFINED


def test_engine_reports_distribution_per_strategy():
    r = evaluate(golden_frames())
    assert {"ALL:return_pct", "ALL:net_pnl", "APEX-V1:return_pct", "APEX-V1:net_pnl"} <= set(r.distribution)
    p = r.distribution["APEX-V1:net_pnl"].stats
    assert p["p50"].value == pytest.approx(191.10) and p["p10"].available  # golden has 3 closed trades and min_trades=3 in LOW_CFG


# ------------------------------------------------------------ concentration
def _positions(pnls):
    return pd.DataFrame({
        "position_key": [f"P{i}" for i in range(len(pnls))], "net_pnl": pnls, "ticker": ["A", "A", "B", "C", "D", "E", "F"][: len(pnls)],
        "strategy_version": "S", "regime_at_entry": "R", "asset_class": "ETF",
    })


def test_concentration_hand_values_top1_top5():
    pnls = [500.0, 200.0, 100.0, 50.0, 30.0, 20.0, -100.0]  # total 800, gross profit 900
    v = analysis.concentration(_positions(pnls), pd.DataFrame())["trade"]
    assert v.total_net_pnl == 800 and v.gross_profit == 900 and v.top1.key == "P0"
    assert v.top1.share_of_total_pnl == pytest.approx(500 / 800) and v.top1.share_of_gross_profit == pytest.approx(500 / 900)
    assert v.top5_share_of_total_pnl == pytest.approx(880 / 800)  # top 5 exceed 100% when losers exist: reported as is
    assert v.top5_share_of_gross_profit == pytest.approx(880 / 900)
    asset = analysis.concentration(_positions(pnls), pd.DataFrame())["asset"]
    assert asset.top1.key == "A" and asset.top1.share_of_total_pnl == pytest.approx(700 / 800)


def test_concentration_of_a_non_positive_total_reports_no_share_of_total():
    v = analysis.concentration(_positions([100.0, -300.0]), pd.DataFrame())["trade"]
    assert v.top1.share_of_total_pnl is None and v.top5_share_of_total_pnl is None
    assert v.top1.share_of_gross_profit == pytest.approx(1.0) and "not positive" in v.note


def test_concentration_without_any_profit_has_no_shares_at_all():
    v = analysis.concentration(_positions([-10.0, -20.0]), pd.DataFrame())["trade"]
    assert v.top1.share_of_total_pnl is None and v.top1.share_of_gross_profit is None and v.top5_share_of_gross_profit is None


def test_quarter_and_month_concentration_use_daily_pnl():
    es = build_equity_series(daily_states([100_100, 100_300, 100_250, 100_650], start="2024-03-27"), PerformanceConfig(), initial_equity=100_000)
    view = analysis.concentration(pd.DataFrame(), es.daily)
    # 2024-03-27, 28 (Q1/Mar) then 03-29 (Fri) and 04-01 (Mon, Q2/Apr)
    assert {r.key: r.net_pnl for r in view["month"].rows} == pytest.approx({"2024-03": 250.0, "2024-04": 400.0})
    assert view["quarter"].top1.key == "2024Q2" and view["quarter"].top1.share_of_total_pnl == pytest.approx(400 / 650)


def test_golden_concentration_by_regime_and_class():
    r = evaluate(golden_frames())
    assert r.concentration["asset_class"].top1.key == "ETF" and r.concentration["asset_class"].top1.share_of_total_pnl == pytest.approx(1.0)
    assert r.concentration["regime"].top1.key == "Bull / Low Vol"


# ------------------------------------------------------------ stability
def _long_series():
    # Feb 1 -> Apr 30 2024 business days, +0.1% every day (equity compounding)
    dates = pd.bdate_range("2024-02-01", "2024-04-30")
    eq = 100_000.0 * (1.001 ** np.arange(1, len(dates) + 1))
    rows = daily_states(list(eq), start="2024-02-01")
    return build_equity_series(rows, PerformanceConfig(), initial_equity=100_000.0)


def test_monthly_quarterly_yearly_periods_and_completeness_flags():
    es = _long_series()
    view = analysis.stability(pd.DataFrame(columns=["status"]), es.daily, PerformanceConfig(), 100_000.0)
    assert [p.period for p in view.monthly] == ["2024-02", "2024-03", "2024-04"]
    assert [p.complete for p in view.monthly] == [True, True, True]
    assert [p.period for p in view.quarterly] == ["2024Q1", "2024Q2"] and [p.period for p in view.yearly] == ["2024"]
    # Q1 covers Feb-Mar only (data starts Feb 1): incomplete; Q2 covers Apr only: incomplete
    assert [p.complete for p in view.quarterly] == [False, False] and view.yearly[0].complete is False


def test_period_returns_chain_to_the_total_and_first_period_is_relative_to_initial_equity():
    es = _long_series()
    view = analysis.stability(pd.DataFrame(columns=["status"]), es.daily, PerformanceConfig(), 100_000.0)
    chained = np.prod([1 + p.period_return for p in view.monthly]) - 1
    assert chained == pytest.approx(es.daily["cumulative_return"].iloc[-1])
    feb_days = int((es.daily.index.month == 2).sum())
    assert view.monthly[0].period_return == pytest.approx(1.001 ** feb_days - 1)
    assert sum(p.observation_days for p in view.monthly) == len(es.daily)  # nothing omitted


def test_period_sharpe_is_insufficient_when_a_month_has_too_few_days():
    es = _long_series()
    view = analysis.stability(pd.DataFrame(columns=["status"]), es.daily, PerformanceConfig(), 100_000.0)
    assert all(p.sharpe.status == MetricStatus.INSUFFICIENT_DATA for p in view.monthly)  # ~21 days < 30


def test_stability_reports_every_period_including_losing_ones():
    rows = daily_states([100_500, 99_000, 98_000, 99_500], start="2024-05-29")  # ends in June after a May loss
    es = build_equity_series(rows, PerformanceConfig(), initial_equity=100_000)
    view = analysis.stability(pd.DataFrame(columns=["status"]), es.daily, PerformanceConfig(), 100_000.0)
    by = {p.period: p for p in view.monthly}
    # May 29-31 close at 100_500, 99_000, 98_000; the only June day closes at 99_500
    assert by["2024-05"].period_return == pytest.approx(98_000 / 100_000 - 1) and by["2024-06"].period_return == pytest.approx(99_500 / 98_000 - 1)
    assert by["2024-05"].max_drawdown == pytest.approx(98_000 / 100_500 - 1)


def test_period_trade_counts_and_win_rates_use_exit_dates():
    r = evaluate(golden_frames())
    (june,) = [p for p in r.stability.monthly if p.period == "2024-06"]
    assert june.trade_count == 3 and june.win_rate.value == pytest.approx(2 / 3) and june.complete is False


def test_rolling_windows_shape_and_values():
    r = evaluate(golden_frames(), PerformanceConfig(metrics=LOW_CFG.metrics, rolling_trade_window=2, rolling_day_window=3, bootstrap_resamples=50))
    rt = r.stability.rolling_trades  # closed trades in exit order: T2 (-209.90), T1 (+949.50), T3 (+191.10)
    assert rt["rolling_net_pnl"].tolist() == pytest.approx([-209.9 + 949.5, 949.5 + 191.1])
    assert rt["rolling_win_rate"].tolist() == pytest.approx([0.5, 1.0])
    rd = r.stability.rolling_days
    daily = r.equity.daily["daily_return"].to_numpy()
    assert len(rd) == len(daily) - 2
    assert rd["rolling_return"].iloc[0] == pytest.approx(np.prod(1 + daily[:3]) - 1)
    assert rd["rolling_volatility"].iloc[-1] == pytest.approx(np.std(daily[-3:], ddof=1))


def test_rolling_windows_are_empty_when_history_is_shorter_than_the_window():
    r = evaluate(golden_frames(), PerformanceConfig(metrics=LOW_CFG.metrics, rolling_trade_window=50, rolling_day_window=50, bootstrap_resamples=50))
    assert r.stability.rolling_trades.empty and r.stability.rolling_days.empty
