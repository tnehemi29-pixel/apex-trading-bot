"""Return-series and trade-level metrics with explicit methodology,
sufficiency thresholds and INSUFFICIENT_DATA handling (spec sections 2, 13,
30).

Formulas are the already-validated ones in `apex.research.metrics` (reused,
not re-derived): Sharpe = mean(excess)/std(excess, ddof=1) * sqrt(P);
Sortino = mean(excess)/std of *negative* excess returns * sqrt(P) (the
downside deviation is the sample std of the negative-return subset --
this is APEX's own historical definition, kept for consistency with every
prior research number, and documented here rather than silently changed);
Calmar = CAGR / |max drawdown|.

Return frequency and annualization (spec section 13): annualized metrics
are computed ONLY from the canonical DAILY series (end-of-day equity per
market-local calendar day), annualized with `periods_per_year` (252). They
are never computed from intraday snapshots, whose spacing is irregular and
event-driven. The risk-free rate is 0 by default (APEX's research metrics
have always assumed 0), configurable in `MetricConfig.risk_free_rate`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from apex.performance.common import (
    MetricConfig, MetricResult, MetricStatus, insufficient, ok, undefined, unavailable,
)
from apex.research import metrics as research_metrics

M_TOTAL_RETURN = "Compounded product of (1 + daily_return) - 1 over the daily series; equals end equity / initial equity - 1."
M_MEAN_DAILY = "Arithmetic mean of daily returns (end-of-day equity to end-of-day equity; first day vs. initial equity)."
M_ANNUALIZED_RETURN = (
    "CAGR = (end/start)^(periods_per_year / n_daily_observations) - 1, from the daily series only "
    "(apex.research.metrics.cagr)."
)
M_VOL = "Sample standard deviation (ddof=1) of daily returns."
M_ANN_VOL = "Daily standard deviation * sqrt(periods_per_year); daily series only."
M_SHARPE = (
    "mean(daily excess return) / std(daily excess return, ddof=1) * sqrt(periods_per_year); excess = return - "
    "risk_free_rate/periods_per_year; daily series only (apex.research.metrics.sharpe_ratio)."
)
M_SORTINO = (
    "mean(daily excess return) / std(negative daily excess returns, ddof=1) * sqrt(periods_per_year); "
    "downside = the subset of strictly negative excess returns (apex.research.metrics.sortino_ratio); needs >= 2 "
    "negative observations."
)
M_MAX_DD = "Minimum of (equity / running peak - 1) over the daily equity series, with initial equity as the first peak."
M_CALMAR = "Annualized return (CAGR) / |max drawdown| over the same daily series."
M_WIN_RATE = "Fraction of closed trades with net P&L > 0, among closed trades with non-zero net P&L (zero-P&L trades excluded, as in apex.research.metrics.win_rate)."
M_PROFIT_FACTOR = "Sum of winning closed-trade net P&L / |sum of losing closed-trade net P&L|."
M_AVG_WIN = "Mean net P&L of closed trades with net P&L > 0."
M_AVG_LOSS = "Mean net P&L of closed trades with net P&L < 0 (reported as a negative number)."
M_LARGEST_WIN = "Maximum net P&L over closed trades (reported only if positive)."
M_LARGEST_LOSS = "Minimum net P&L over closed trades (reported only if negative)."
M_TRADE_COUNT = "Number of fully closed positions (a position closed in several partial exits counts once)."
M_HOLDING = "Mean holding period in seconds over fully closed positions (entry fill time to final exit fill time)."


def _period(index: pd.Index | None) -> str:
    if index is None or len(index) == 0:
        return "no observations"
    return f"{pd.Timestamp(index[0]).date()} to {pd.Timestamp(index[-1]).date()}"


# A standard deviation below this is float noise from identical returns, not variance: dividing by it would
# produce an astronomically large "Sharpe" (found by test: 10 identical returns gave 6.9e16 via apex.research.metrics).
_MIN_STD = 1e-12


def total_return(returns: pd.Series, cfg: MetricConfig) -> MetricResult:
    n = int(returns.notna().sum())
    if n < 1:
        return insufficient(_period(returns.index), n, M_TOTAL_RETURN, 1)
    return ok(float((1 + returns.dropna()).prod() - 1), _period(returns.index), n, M_TOTAL_RETURN)


def daily_return_stats(returns: pd.Series, cfg: MetricConfig) -> dict[str, MetricResult]:
    r = returns.dropna()
    n, period = len(r), _period(r.index)
    out: dict[str, MetricResult] = {}
    out["mean_daily_return"] = ok(float(r.mean()), period, n, M_MEAN_DAILY) if n >= 1 else insufficient(period, n, M_MEAN_DAILY, 1)
    if n < cfg.min_obs_volatility:
        out["volatility"] = insufficient(period, n, M_VOL, cfg.min_obs_volatility)
        out["annualized_volatility"] = insufficient(period, n, M_ANN_VOL, cfg.min_obs_volatility)
    else:
        sd = float(r.std())
        out["volatility"] = ok(sd, period, n, M_VOL)
        out["annualized_volatility"] = ok(sd * math.sqrt(cfg.periods_per_year), period, n, M_ANN_VOL)
    return out


def annualized_return(returns: pd.Series, cfg: MetricConfig) -> MetricResult:
    r = returns.dropna()
    n, period = len(r), _period(r.index)
    if n < cfg.min_obs_annualized:
        return insufficient(period, n, M_ANNUALIZED_RETURN, cfg.min_obs_annualized)
    value = research_metrics.cagr(r, cfg.periods_per_year)
    if math.isnan(value):
        return undefined(period, n, M_ANNUALIZED_RETURN, "terminal equity is non-positive")
    return ok(value, period, n, M_ANNUALIZED_RETURN)


def sharpe(returns: pd.Series, cfg: MetricConfig) -> MetricResult:
    r = returns.dropna()
    n, period = len(r), _period(r.index)
    if n < cfg.min_obs_risk_adjusted:
        return insufficient(period, n, M_SHARPE, cfg.min_obs_risk_adjusted)
    if float(r.std()) < _MIN_STD:
        return undefined(period, n, M_SHARPE, "zero variance in returns")
    value = research_metrics.sharpe_ratio(r, cfg.risk_free_rate, cfg.periods_per_year)
    if math.isnan(value):
        return undefined(period, n, M_SHARPE, "zero variance in returns")
    return ok(value, period, n, M_SHARPE)


def sortino(returns: pd.Series, cfg: MetricConfig) -> MetricResult:
    r = returns.dropna()
    n, period = len(r), _period(r.index)
    if n < cfg.min_obs_risk_adjusted:
        return insufficient(period, n, M_SORTINO, cfg.min_obs_risk_adjusted)
    excess = r - cfg.risk_free_rate / cfg.periods_per_year
    downside = excess[excess < 0]
    if len(downside) < 2 or float(downside.std()) < _MIN_STD:
        return undefined(period, n, M_SORTINO, "fewer than 2 negative observations, or zero downside deviation")
    value = research_metrics.sortino_ratio(r, cfg.risk_free_rate, cfg.periods_per_year)
    if math.isnan(value):
        return undefined(period, n, M_SORTINO, "fewer than 2 negative observations, or zero downside deviation")
    return ok(value, period, n, M_SORTINO)


def max_drawdown_from_returns(returns: pd.Series, cfg: MetricConfig) -> MetricResult:
    r = returns.dropna()
    n, period = len(r), _period(r.index)
    if n < 1:
        return insufficient(period, n, M_MAX_DD, 1)
    return ok(research_metrics.max_drawdown(r), period, n, M_MAX_DD)


def calmar(returns: pd.Series, cfg: MetricConfig) -> MetricResult:
    r = returns.dropna()
    n, period = len(r), _period(r.index)
    if n < cfg.min_obs_annualized:
        return insufficient(period, n, M_CALMAR, cfg.min_obs_annualized)
    value = research_metrics.calmar_ratio(r, cfg.periods_per_year)
    if math.isnan(value):
        return undefined(period, n, M_CALMAR, "no drawdown in the period, or non-positive terminal equity")
    return ok(value, period, n, M_CALMAR)


def return_metrics(returns: pd.Series, cfg: MetricConfig) -> dict[str, MetricResult]:
    """All return-series metrics for one daily return series."""
    out = {"total_return": total_return(returns, cfg)}
    out.update(daily_return_stats(returns, cfg))
    out["annualized_return"] = annualized_return(returns, cfg)
    out["sharpe_ratio"] = sharpe(returns, cfg)
    out["sortino_ratio"] = sortino(returns, cfg)
    out["maximum_drawdown"] = max_drawdown_from_returns(returns, cfg)
    out["calmar_ratio"] = calmar(returns, cfg)
    return out


def trade_metrics(net_pnl: pd.Series, holding_seconds: pd.Series | None, cfg: MetricConfig, period: str = "all closed trades") -> dict[str, MetricResult]:
    """Trade-level metrics over CLOSED positions' net P&L (dollars)."""
    pnl = net_pnl.dropna()
    n = len(pnl)
    out: dict[str, MetricResult] = {"trade_count": ok(float(n), period, n, M_TRADE_COUNT)}

    def need(name: str, method: str, minimum: int = 1) -> MetricResult | None:
        if n < minimum:
            out[name] = insufficient(period, n, method, minimum)
            return out[name]
        return None

    nonzero = pnl[pnl != 0]
    if not need("win_rate", M_WIN_RATE):
        if len(nonzero) == 0:
            out["win_rate"] = undefined(period, n, M_WIN_RATE, "all closed trades had exactly zero P&L")
        else:
            out["win_rate"] = ok(float((nonzero > 0).mean()), period, len(nonzero), M_WIN_RATE)

    if not need("profit_factor", M_PROFIT_FACTOR):
        gains, losses = float(pnl[pnl > 0].sum()), float(-pnl[pnl < 0].sum())
        if losses == 0:
            out["profit_factor"] = undefined(period, n, M_PROFIT_FACTOR, "no losing trades: ratio undefined (not infinity)")
        else:
            out["profit_factor"] = ok(gains / losses, period, n, M_PROFIT_FACTOR)

    wins, losses_s = pnl[pnl > 0], pnl[pnl < 0]
    out["average_win"] = ok(float(wins.mean()), period, len(wins), M_AVG_WIN) if len(wins) else (
        insufficient(period, 0, M_AVG_WIN, 1) if n == 0 else MetricResult(None, period, 0, M_AVG_WIN, MetricStatus.UNDEFINED, "no winning trades"))
    out["average_loss"] = ok(float(losses_s.mean()), period, len(losses_s), M_AVG_LOSS) if len(losses_s) else (
        insufficient(period, 0, M_AVG_LOSS, 1) if n == 0 else MetricResult(None, period, 0, M_AVG_LOSS, MetricStatus.UNDEFINED, "no losing trades"))
    out["largest_win"] = ok(float(wins.max()), period, len(wins), M_LARGEST_WIN) if len(wins) else (
        insufficient(period, 0, M_LARGEST_WIN, 1) if n == 0 else MetricResult(None, period, 0, M_LARGEST_WIN, MetricStatus.UNDEFINED, "no winning trades"))
    out["largest_loss"] = ok(float(losses_s.min()), period, len(losses_s), M_LARGEST_LOSS) if len(losses_s) else (
        insufficient(period, 0, M_LARGEST_LOSS, 1) if n == 0 else MetricResult(None, period, 0, M_LARGEST_LOSS, MetricStatus.UNDEFINED, "no losing trades"))

    if holding_seconds is None:
        out["average_holding_period"] = unavailable(period, M_HOLDING, "holding period not available in source records")
    else:
        h = holding_seconds.dropna()
        out["average_holding_period"] = ok(float(h.mean()), period, len(h), M_HOLDING) if len(h) else insufficient(period, 0, M_HOLDING, 1)
    return out


def profit_factor_of(values: pd.Series) -> float | None:
    v = values.dropna()
    losses = -v[v < 0].sum()
    if losses == 0:
        return None
    return float(v[v > 0].sum() / losses)


def win_rate_of(values: pd.Series) -> float | None:
    v = values.dropna()
    v = v[v != 0]
    if len(v) == 0:
        return None
    return float((v > 0).mean())


def as_float(m: MetricResult | None) -> float | None:
    return m.value if m is not None and m.available else None


def nan_to_none(x) -> float | None:
    if x is None:
        return None
    try:
        return None if (isinstance(x, float) and (np.isnan(x) or np.isinf(x))) else float(x)
    except (TypeError, ValueError):
        return None
