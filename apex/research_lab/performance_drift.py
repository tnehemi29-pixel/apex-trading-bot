"""Performance drift (spec section 17): recent PROSPECTIVE paper performance vs a
stated historical/OOS baseline, using the Phase 7 performance engine's results.

Emits `PerformanceDriftEvent`s describing the deviation and its methodology. It
does NOT say the strategy "failed": a deviation is reported in either direction
(ADVERSE / FAVORABLE), with its severity from preregistered-style monitoring
thresholds, and only ever becomes a research event. Metrics needing more data
than the window provides are INSUFFICIENT_DATA, never a number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from apex.research import metrics as rm
from apex.research_lab.common import TriggerType, hash_of, to_plain
from apex.research_lab.drift import ResearchEvent


@dataclass(frozen=True)
class PerformanceDriftConfig:
    window_days: int = 21
    min_days: int = 15  # below this many observations in the window nothing is concluded
    z_moderate: float = 2.0
    z_high: float = 3.0
    drawdown_ratio_moderate: float = 1.5
    drawdown_ratio_high: float = 2.0
    cost_ratio_moderate: float = 1.5
    cost_ratio_high: float = 2.5


DEFAULT_PERFORMANCE_DRIFT_CONFIG = PerformanceDriftConfig()


@dataclass(frozen=True)
class PerformanceBaseline:
    """What 'normal' looked like, from a named historical / OOS period."""
    period: str
    mean_daily_return: float
    daily_return_std: float
    n_days: int
    win_rate: float | None
    trades_per_day: float | None
    max_drawdown: float | None
    cost_drag_share_of_gross: float | None
    sharpe: float | None = None


@dataclass(frozen=True)
class PerformanceDriftEvent:
    metric: str
    baseline_period: str
    current_period: str
    observed_value: float | None
    baseline_value: float | None
    severity: str
    methodology: str
    direction: str  # ADVERSE | FAVORABLE | NONE
    status: str  # OK | INSUFFICIENT_DATA
    z_score: float | None = None


def baseline_from_result(result: Any, period_label: str, label: str | None = None) -> PerformanceBaseline:
    """Builds a baseline from a Phase 7 `PerformanceResult` (or one label of its provenance split)."""
    daily = result.equity.daily
    r = daily["daily_return"].dropna()
    closed = result.positions[result.positions["status"] == "CLOSED"] if len(result.positions) else result.positions
    metrics = result.metrics
    wr = metrics.get("win_rate")
    cd = result.costs.overall.cost_drag_share_of_gross
    return PerformanceBaseline(
        period=period_label, mean_daily_return=float(r.mean()), daily_return_std=float(r.std(ddof=1)) if len(r) > 1 else float("nan"), n_days=int(len(r)),
        win_rate=wr.value if wr is not None and wr.available else None, trades_per_day=(len(closed) / len(r)) if len(r) else None,
        max_drawdown=float(result.drawdowns.max_drawdown) if result.drawdowns.max_drawdown is not None else None,
        cost_drag_share_of_gross=cd.value if cd.available else None,
        sharpe=metrics["sharpe_ratio"].value if "sharpe_ratio" in metrics and metrics["sharpe_ratio"].available else None,
    )


def baseline_from_returns(period: str, net: pd.Series, trades: int | None = None, win_rate: float | None = None, cost_drag: float | None = None) -> PerformanceBaseline:
    """Baseline from a research (walk-forward/OOS) return series."""
    r = net.dropna()
    return PerformanceBaseline(period, float(r.mean()), float(r.std(ddof=1)) if len(r) > 1 else float("nan"), int(len(r)),
                               win_rate if win_rate is not None else rm.win_rate(r), (trades / len(r)) if trades is not None and len(r) else None,
                               float(rm.max_drawdown(r)) if len(r) else None, cost_drag, rm.sharpe_ratio(r) if len(r) > 1 else None)


def _sev(z: float, cfg: PerformanceDriftConfig) -> str:
    a = abs(z)
    return "HIGH" if a >= cfg.z_high else "MODERATE" if a >= cfg.z_moderate else "NONE"


def _ev(metric: str, base: PerformanceBaseline, cur_label: str, observed, baseline_value, severity: str, method: str, direction: str, status: str = "OK", z=None):
    f = lambda x: None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)  # noqa: E731
    return PerformanceDriftEvent(metric, base.period, cur_label, f(observed), f(baseline_value), severity, method, direction, status, f(z))


def detect_performance_drift(current: Any, baseline: PerformanceBaseline, cfg: PerformanceDriftConfig = DEFAULT_PERFORMANCE_DRIFT_CONFIG) -> list[PerformanceDriftEvent]:
    daily = current.equity.daily
    win = daily.iloc[-cfg.window_days:]
    r = win["daily_return"].dropna()
    cur_label = f"last {len(win)} observed days ({win.index[0].date() if len(win) else 'n/a'} to {win.index[-1].date() if len(win) else 'n/a'})"
    out: list[PerformanceDriftEvent] = []

    def insufficient(metric: str, method: str) -> PerformanceDriftEvent:
        return _ev(metric, baseline, cur_label, None, None, "NONE", method + f" (needs >= {cfg.min_days} days)", "NONE", "INSUFFICIENT_DATA")

    m_ret = "z = (mean_current - mean_baseline) / (std_baseline / sqrt(n_current)); rolling window of daily returns"
    if len(r) < cfg.min_days or not np.isfinite(baseline.daily_return_std) or baseline.daily_return_std == 0:
        out.append(insufficient("rolling_return", m_ret))
    else:
        z = (r.mean() - baseline.mean_daily_return) / (baseline.daily_return_std / math.sqrt(len(r)))
        out.append(_ev("rolling_return", baseline, cur_label, r.mean(), baseline.mean_daily_return, _sev(z, cfg), m_ret, "ADVERSE" if z < 0 else "FAVORABLE", z=z))

    m_sh = "annualized Sharpe of the current window vs the baseline Sharpe; difference reported, severity from the return z-score above (Sharpe over a short window is noisy)"
    if len(r) < cfg.min_days or r.std() == 0 or baseline.sharpe is None:
        out.append(insufficient("rolling_sharpe", m_sh))
    else:
        sh = rm.sharpe_ratio(r)
        zsev = next((e.severity for e in out if e.metric == "rolling_return"), "NONE")
        out.append(_ev("rolling_sharpe", baseline, cur_label, sh, baseline.sharpe, zsev, m_sh, "ADVERSE" if sh < baseline.sharpe else "FAVORABLE"))

    closed = current.positions[current.positions["status"] == "CLOSED"] if len(current.positions) else current.positions
    m_wr = "binomial z of the window win rate vs the baseline win rate (closed trades in the window, zero-P&L excluded)"
    if len(win) and len(closed) and baseline.win_rate is not None:
        exit_day = closed["exit_timestamp"].dt.tz_convert(current.config.market_tz).dt.tz_localize(None).dt.normalize()
        cw = closed[(exit_day >= win.index[0]) & (exit_day <= win.index[-1])]["realized_net"]
        cw = cw[cw != 0]
    else:
        cw = pd.Series(dtype=float)
    if len(cw) < 10 or baseline.win_rate is None or not 0 < baseline.win_rate < 1:
        out.append(_ev("rolling_win_rate", baseline, cur_label, None, baseline.win_rate, "NONE", m_wr + " (needs >= 10 trades)", "NONE", "INSUFFICIENT_DATA"))
    else:
        p0, obs = baseline.win_rate, float((cw > 0).mean())
        z = (obs - p0) / math.sqrt(p0 * (1 - p0) / len(cw))
        out.append(_ev("rolling_win_rate", baseline, cur_label, obs, p0, _sev(z, cfg), m_wr, "ADVERSE" if z < 0 else "FAVORABLE", z=z))

    m_dd = "max drawdown of the window / baseline max drawdown (both magnitudes)"
    if len(r) < cfg.min_days or not baseline.max_drawdown:
        out.append(insufficient("rolling_drawdown", m_dd))
    else:
        cur_dd = float(rm.max_drawdown(r))
        ratio = abs(cur_dd) / abs(baseline.max_drawdown)
        sev = "HIGH" if ratio >= cfg.drawdown_ratio_high else "MODERATE" if ratio >= cfg.drawdown_ratio_moderate else "NONE"
        out.append(_ev("rolling_drawdown", baseline, cur_label, cur_dd, baseline.max_drawdown, sev, m_dd, "ADVERSE" if ratio > 1 else "FAVORABLE"))

    m_tf = "Poisson z of trades in the window vs baseline trades/day * days"
    if len(win) < cfg.min_days or baseline.trades_per_day is None or baseline.trades_per_day <= 0:
        out.append(insufficient("rolling_trade_frequency", m_tf))
    else:
        exit_day = closed["exit_timestamp"].dt.tz_convert(current.config.market_tz).dt.tz_localize(None).dt.normalize() if len(closed) else pd.Series(dtype="datetime64[ns]")
        n_tr = int(((exit_day >= win.index[0]) & (exit_day <= win.index[-1])).sum()) if len(closed) else 0
        exp = baseline.trades_per_day * len(win)
        z = (n_tr - exp) / math.sqrt(exp)
        out.append(_ev("rolling_trade_frequency", baseline, cur_label, n_tr / len(win), baseline.trades_per_day, _sev(z, cfg), m_tf, "ADVERSE" if z < 0 else "FAVORABLE", z=z))

    m_cd = "window cost drag share of gross / baseline cost drag share (whole-history cost drag used when the window has no separable costs)"
    cur_cd = current.costs.overall.cost_drag_share_of_gross
    if not cur_cd.available or baseline.cost_drag_share_of_gross in (None, 0):
        out.append(insufficient("rolling_cost_drag", m_cd))
    else:
        ratio = cur_cd.value / baseline.cost_drag_share_of_gross
        sev = "HIGH" if ratio >= cfg.cost_ratio_high else "MODERATE" if ratio >= cfg.cost_ratio_moderate else "NONE"
        out.append(_ev("rolling_cost_drag", baseline, cur_label, cur_cd.value, baseline.cost_drag_share_of_gross, sev, m_cd, "ADVERSE" if ratio > 1 else "FAVORABLE"))
    return out


_METRIC_TRIGGER = {"rolling_trade_frequency": TriggerType.TRADE_FREQUENCY_DRIFT, "rolling_cost_drag": TriggerType.COST_DRIFT}


def performance_event_to_research_event(e: PerformanceDriftEvent, when: str) -> ResearchEvent | None:
    if e.status != "OK" or e.severity == "NONE":
        return None
    trig = _METRIC_TRIGGER.get(e.metric, TriggerType.PERFORMANCE_DRIFT)
    eid = "EVT-" + hash_of({"m": e.metric, "b": e.baseline_period, "c": e.current_period})[:12]
    return ResearchEvent(eid, "PERFORMANCE_DRIFT", trig.value, e.severity, e.metric, to_plain(e), when)
