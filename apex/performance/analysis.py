"""Trade distribution (spec 15), concentration (16) and stability (17)
analyses. Purely descriptive: nothing here interprets concentration or a
period's result as good or bad, and no period is omitted (incomplete
calendar periods are shown and FLAGGED, never dropped or hand-picked).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from apex.performance import metrics as m
from apex.performance.common import MetricResult, MetricStatus, PerformanceConfig, insufficient, ok

PERCENTILES = (10, 25, 50, 75, 90)


# ---------------------------------------------------------------- distribution
@dataclass
class DistributionStats:
    label: str
    trade_count: int
    stats: dict[str, MetricResult]


def trade_distribution(values: pd.Series, label: str, cfg: PerformanceConfig, unit: str) -> DistributionStats:
    """Distribution of per-trade `values` (net return fraction or net $ P&L)
    over CLOSED trades. Needs `min_trades_distribution` trades; skewness
    needs >= 3 (pandas' bias-adjusted sample skewness)."""
    v = values.dropna()
    n = len(v)
    need = cfg.metrics.min_trades_distribution
    period = f"{label} ({unit})"
    meth = "Descriptive statistic over closed-trade values; percentiles use linear interpolation (numpy default)."
    names = ["mean", "median", "std", "skewness", "min", "max"] + [f"p{q}" for q in PERCENTILES]
    if n < need:
        return DistributionStats(label, n, {k: insufficient(period, n, meth, need) for k in names})
    out = {
        "mean": ok(float(v.mean()), period, n, meth), "median": ok(float(v.median()), period, n, meth),
        "std": ok(float(v.std()), period, n, meth), "min": ok(float(v.min()), period, n, meth), "max": ok(float(v.max()), period, n, meth),
    }
    # pandas returns 0.0 (not NaN) for a constant sample; a constant sample has no defined skewness.
    sk = float(v.skew()) if n >= 3 and float(v.std()) > 1e-12 else float("nan")
    out["skewness"] = ok(sk, period, n, meth) if not np.isnan(sk) else MetricResult(None, period, n, meth, MetricStatus.UNDEFINED, "zero variance")
    for q in PERCENTILES:
        out[f"p{q}"] = ok(float(np.percentile(v.to_numpy(), q)), period, n, meth)
    return DistributionStats(label, n, out)


# ---------------------------------------------------------------- concentration
@dataclass
class ConcentrationRow:
    key: str
    net_pnl: float
    share_of_total_pnl: float | None  # None when portfolio total P&L <= 0
    share_of_gross_profit: float | None  # None when there is no gross profit


@dataclass
class ConcentrationView:
    dimension: str
    total_net_pnl: float
    gross_profit: float
    group_count: int
    top1: ConcentrationRow | None
    top5_share_of_total_pnl: float | None
    top5_share_of_gross_profit: float | None
    rows: list[ConcentrationRow] = field(default_factory=list)
    note: str = ""


def _view(dimension: str, pnl_by_key: pd.Series, top_n: int = 5) -> ConcentrationView:
    s = pnl_by_key.dropna()
    total = float(s.sum()) if len(s) else 0.0
    gross_profit = float(s[s > 0].sum()) if len(s) else 0.0
    ordered = s.sort_values(ascending=False, kind="stable")
    rows = [ConcentrationRow(str(k), float(v), (float(v) / total) if total > 0 else None,
                             (float(v) / gross_profit) if gross_profit > 0 and v > 0 else None) for k, v in ordered.items()]
    top_slice = ordered.iloc[:top_n]
    top5_total = float(top_slice.sum()) / total if total > 0 and len(s) else None
    top5_gp = float(top_slice[top_slice > 0].sum()) / gross_profit if gross_profit > 0 else None
    note = ("share of total P&L is not reported because total net P&L is not positive (a share of a non-positive total is misleading); "
            "share of gross profit is reported instead" if total <= 0 and len(s) else "")
    return ConcentrationView(dimension, total, gross_profit, len(s), rows[0] if rows else None, top5_total, top5_gp, rows, note)


def concentration(positions: pd.DataFrame, daily: pd.DataFrame) -> dict[str, ConcentrationView]:
    """Concentration of net P&L by trade, asset, strategy, regime, asset class,
    month and quarter. Trade concentration uses positions (closed and open)
    with non-zero P&L exposure; month/quarter concentration uses the daily
    equity P&L, which reconciles to the portfolio ledger."""
    out: dict[str, ConcentrationView] = {}
    if len(positions):
        out["trade"] = _view("trade", positions.set_index("position_key")["net_pnl"])
        for dim, col in (("asset", "ticker"), ("strategy", "strategy_version"), ("regime", "regime_at_entry"), ("asset_class", "asset_class")):
            out[dim] = _view(dim, positions.groupby(positions[col].astype(str))["net_pnl"].sum())
    if len(daily):
        idx = pd.DatetimeIndex(daily.index)
        out["month"] = _view("month", daily["daily_pnl"].groupby(idx.to_period("M").astype(str)).sum())
        out["quarter"] = _view("quarter", daily["daily_pnl"].groupby(idx.to_period("Q").astype(str)).sum())
    return out


# ---------------------------------------------------------------- stability
@dataclass
class PeriodStats:
    period: str
    start: pd.Timestamp
    end: pd.Timestamp
    complete: bool
    observation_days: int
    period_return: float | None
    trade_count: int
    win_rate: MetricResult
    sharpe: MetricResult
    max_drawdown: float | None


def _period_stats(label: str, freq: str, daily: pd.DataFrame, closed: pd.DataFrame, cfg: PerformanceConfig, initial_equity: float | None) -> list[PeriodStats]:
    if daily.empty:
        return []
    idx = pd.DatetimeIndex(daily.index)
    per = idx.to_period(freq)
    first_obs, last_obs = idx.min(), idx.max()
    slack = pd.Timedelta(days=cfg.period_completeness_slack_days)
    out: list[PeriodStats] = []
    prev_close = initial_equity
    exit_dates = pd.DatetimeIndex([])
    if len(closed):
        et = closed["exit_timestamp"]
        exit_dates = pd.DatetimeIndex(et.dt.tz_convert(cfg.market_tz).dt.tz_localize(None).dt.normalize())
    for p in pd.PeriodIndex(sorted(set(per))):
        mask = per == p
        sub = daily[mask]
        p_start, p_end = p.start_time.normalize(), p.end_time.normalize()
        complete = bool(first_obs <= p_start + slack and last_obs >= p_end - slack)
        start_eq = prev_close if prev_close else None
        end_eq = float(sub["equity"].iloc[-1])
        ret = (end_eq / start_eq - 1) if start_eq else None
        rets = sub["daily_return"]
        base = start_eq if start_eq else float(sub["equity"].iloc[0])
        path = np.concatenate([[base], sub["equity"].to_numpy()])
        dd = float((path / np.maximum.accumulate(path) - 1).min())
        cl = closed[(exit_dates >= p_start) & (exit_dates <= p_end)] if len(closed) else closed
        out.append(PeriodStats(
            period=str(p), start=p_start, end=p_end, complete=complete, observation_days=len(sub), period_return=ret,
            trade_count=len(cl), win_rate=m.trade_metrics(cl["realized_net"] if len(cl) else pd.Series(dtype=float), None, cfg.metrics, str(p))["win_rate"],
            sharpe=m.sharpe(rets, cfg.metrics), max_drawdown=dd,
        ))
        prev_close = end_eq
    return out


@dataclass
class StabilityView:
    monthly: list[PeriodStats] = field(default_factory=list)
    quarterly: list[PeriodStats] = field(default_factory=list)
    yearly: list[PeriodStats] = field(default_factory=list)
    rolling_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolling_days: pd.DataFrame = field(default_factory=pd.DataFrame)
    note: str = "All calendar periods are shown; `complete` marks whether the data covers the whole period (within weekend/holiday slack). Nothing is omitted."


def stability(positions: pd.DataFrame, daily: pd.DataFrame, cfg: PerformanceConfig, initial_equity: float | None) -> StabilityView:
    closed = positions[positions["status"] == "CLOSED"].sort_values("exit_timestamp", kind="stable") if len(positions) else positions
    view = StabilityView(
        monthly=_period_stats("month", "M", daily, closed, cfg, initial_equity),
        quarterly=_period_stats("quarter", "Q", daily, closed, cfg, initial_equity),
        yearly=_period_stats("year", "Y", daily, closed, cfg, initial_equity),
    )
    n = cfg.rolling_trade_window
    if len(closed) >= n:
        pnl = closed["realized_net"].reset_index(drop=True)
        ret = closed["return_pct"].reset_index(drop=True)
        view.rolling_trades = pd.DataFrame({
            "exit_timestamp": closed["exit_timestamp"].reset_index(drop=True), "window_trades": n,
            "rolling_net_pnl": pnl.rolling(n).sum(), "rolling_mean_return": ret.rolling(n).mean(),
            "rolling_win_rate": pnl.rolling(n).apply(lambda w: float((w[w != 0] > 0).mean()) if (w != 0).any() else np.nan, raw=False),
        }).iloc[n - 1:].reset_index(drop=True)
    w = cfg.rolling_day_window
    if len(daily) >= w:
        rr = daily["daily_return"].reset_index(drop=True)
        view.rolling_days = pd.DataFrame({
            "date": daily.index, "window_days": w,
            "rolling_return": (1 + rr).rolling(w).apply(np.prod, raw=True) - 1,
            "rolling_volatility": rr.rolling(w).std(),
        }).iloc[w - 1:].reset_index(drop=True)
    return view
