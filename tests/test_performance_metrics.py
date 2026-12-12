"""Metric definitions, sufficiency thresholds and INSUFFICIENT_DATA handling
(spec sections 2, 13, 30, 31 'Metrics')."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from apex.execution.prospective_evaluation import MILESTONES
from apex.performance import metrics as m
from apex.performance.common import MetricConfig, MetricResult, MetricStatus, jsonable

CFG = MetricConfig()
LOW = MetricConfig(min_obs_volatility=5, min_obs_risk_adjusted=5, min_obs_annualized=5, min_obs_beta=5)
RETS = pd.Series([0.01, -0.01, 0.02, 0.0, -0.005, 0.015, -0.02, 0.01],
                 index=pd.bdate_range("2024-06-10", periods=8))


def test_default_minimums_reuse_the_existing_prospective_milestone():
    assert CFG.min_obs_risk_adjusted == MILESTONES[0] == 30


def test_metric_result_carries_value_period_count_methodology_status():
    r = m.total_return(RETS, CFG)
    assert isinstance(r, MetricResult)
    assert r.value == pytest.approx(float((1 + RETS).prod() - 1))
    assert r.observation_count == 8 and r.status == MetricStatus.OK and r.available
    assert "2024-06-10" in r.period and r.methodology


def test_total_and_mean_return_hand_values():
    assert m.total_return(RETS, CFG).value == pytest.approx(1.01 * 0.99 * 1.02 * 1.0 * 0.995 * 1.015 * 0.98 * 1.01 - 1)
    assert m.daily_return_stats(RETS, CFG)["mean_daily_return"].value == pytest.approx(RETS.mean())


def test_volatility_hand_values():
    st = m.daily_return_stats(RETS, LOW)
    assert st["volatility"].value == pytest.approx(RETS.std(ddof=1))
    assert st["annualized_volatility"].value == pytest.approx(RETS.std(ddof=1) * math.sqrt(252))


def test_sharpe_and_sortino_match_plain_numpy():
    x = RETS.to_numpy()
    assert m.sharpe(RETS, LOW).value == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252))
    downside = x[x < 0]
    assert m.sortino(RETS, LOW).value == pytest.approx(x.mean() / downside.std(ddof=1) * math.sqrt(252))


def test_risk_free_rate_is_applied_per_period():
    cfg = MetricConfig(min_obs_risk_adjusted=5, risk_free_rate=0.0252)  # 0.0252 / 252 = 0.0001 per day
    x = RETS.to_numpy() - 0.0001
    assert m.sharpe(RETS, cfg).value == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252))


def test_max_drawdown_and_calmar_hand_values():
    eq = np.cumprod(1 + RETS.to_numpy())
    peak = np.maximum.accumulate(eq)
    mdd = (eq / peak - 1).min()
    assert m.max_drawdown_from_returns(RETS, CFG).value == pytest.approx(mdd)
    cagr = eq[-1] ** (252 / 8) - 1
    assert m.calmar(RETS, LOW).value == pytest.approx(cagr / abs(mdd))
    assert m.annualized_return(RETS, LOW).value == pytest.approx(cagr)


@pytest.mark.parametrize("fn", [m.sharpe, m.sortino, m.annualized_return, m.calmar])
def test_insufficient_observations_give_null_and_status_never_zero(fn):
    r = fn(RETS, CFG)  # only 8 observations, default minimum is 30
    assert r.value is None and r.status == MetricStatus.INSUFFICIENT_DATA and not r.available
    assert r.observation_count == 8 and "30" in r.note


def test_volatility_needs_minimum_observations():
    r = m.daily_return_stats(RETS.iloc[:3], CFG)["volatility"]
    assert r.value is None and r.status == MetricStatus.INSUFFICIENT_DATA


def test_zero_variance_sharpe_is_undefined_not_zero_or_inf():
    flat = pd.Series([0.001] * 10)
    r = m.sharpe(flat, LOW)
    assert r.value is None and r.status == MetricStatus.UNDEFINED


def test_sortino_needs_two_negative_returns():
    one_neg = pd.Series([0.01, 0.02, -0.01, 0.005, 0.01, 0.02])
    assert m.sortino(one_neg, LOW).status == MetricStatus.UNDEFINED
    assert m.sortino(pd.Series([0.01] * 6), LOW).value is None


def test_calmar_undefined_without_drawdown():
    up = pd.Series([0.01] * 10)
    r = m.calmar(up, LOW)
    assert r.value is None and r.status == MetricStatus.UNDEFINED


def test_empty_series_is_insufficient_not_zero():
    r = m.total_return(pd.Series(dtype=float), CFG)
    assert r.value is None and r.status == MetricStatus.INSUFFICIENT_DATA


def test_trade_metrics_hand_values():
    pnl = pd.Series([100.0, -50.0, 200.0, -25.0, 0.0])
    t = m.trade_metrics(pnl, pd.Series([3600.0, 7200.0, 3600.0, 3600.0, 3600.0]), CFG)
    assert t["trade_count"].value == 5
    assert t["win_rate"].value == pytest.approx(2 / 4)  # the zero-P&L trade is excluded from win rate
    assert t["profit_factor"].value == pytest.approx(300 / 75)
    assert t["average_win"].value == pytest.approx(150.0) and t["average_loss"].value == pytest.approx(-37.5)
    assert t["largest_win"].value == 200.0 and t["largest_loss"].value == -50.0
    assert t["average_holding_period"].value == pytest.approx(4320.0)


def test_trade_metrics_without_trades_are_insufficient():
    t = m.trade_metrics(pd.Series(dtype=float), None, CFG)
    assert t["trade_count"].value == 0  # a count of zero is a real fact
    for k in ("win_rate", "profit_factor", "average_win", "average_loss", "largest_win", "largest_loss"):
        assert t[k].value is None and t[k].status == MetricStatus.INSUFFICIENT_DATA, k
    assert t["average_holding_period"].status == MetricStatus.UNAVAILABLE


def test_profit_factor_without_losses_is_undefined_not_infinite():
    t = m.trade_metrics(pd.Series([10.0, 20.0]), None, CFG)
    assert t["profit_factor"].value is None and t["profit_factor"].status == MetricStatus.UNDEFINED
    assert t["average_loss"].value is None and t["largest_loss"].value is None  # no losers => no fabricated 0


def test_win_rate_all_zero_pnl_is_undefined():
    assert m.trade_metrics(pd.Series([0.0, 0.0]), None, CFG)["win_rate"].status == MetricStatus.UNDEFINED


def test_jsonable_never_emits_nan_or_inf():
    payload = jsonable({"a": float("nan"), "b": float("inf"), "c": np.float64("nan"), "d": pd.NaT, "e": MetricResult(None, "p", 0, "m", MetricStatus.INSUFFICIENT_DATA)})
    text = json.dumps(payload, allow_nan=False)  # raises if any NaN/inf survived
    assert '"value": null' in text and payload["e"]["status"] == "INSUFFICIENT_DATA"


def test_helpers_return_none_for_undefined():
    assert m.win_rate_of(pd.Series([0.0])) is None and m.profit_factor_of(pd.Series([1.0])) is None
    assert m.nan_to_none(float("nan")) is None and m.nan_to_none(1.5) == 1.5
