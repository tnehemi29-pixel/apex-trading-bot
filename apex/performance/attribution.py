"""Attribution of P&L by dimension (spec sections 6-11, 16, 19).

Every attribution table is built from the same POSITION table
(apex.performance.trades) whose `net_pnl` = realized net (closed exits,
after all fees and slippage) + unrealized net (open remainder, after the
remaining entry fees). Because each position belongs to exactly one group per
dimension, group P&L sums to the position table's total, which in turn is
reconciled to the portfolio ledger by the engine -- an attribution table
records that check (`reconciles`, `difference`).

Group time series (for Sharpe / drawdown / volatility of a "sleeve") are
built as: cumulative realized net of that group's exit fills (by market-local
exit date) + that group's unrealized net at each day's last portfolio
snapshot. The sleeve's daily return is its daily P&L divided by the
portfolio's previous end-of-day equity ("contribution return"), so sleeve
returns add up to the portfolio return. This is NOT a stand-alone return on
capital allocated to the sleeve (APEX has no per-sleeve capital accounts);
the row labels it accordingly.

Bucket edges for signal strength / confidence / forecast volatility come only
from configuration (`PerformanceConfig.*_edges`, empty by default => the
dimension is reported as UNBUCKETED). Holding-period buckets are fixed and
descriptive (never tuned).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from apex.performance import metrics as m
from apex.performance.common import MetricConfig, MetricResult, PerformanceConfig, insufficient
from apex.performance.equity_series import local_date

HOLDING_BUCKETS: tuple[tuple[str, float, float], ...] = (  # (label, lower_seconds_inclusive, upper_seconds_exclusive)
    ("<1h", 0.0, 3600.0),
    ("1h to <4h", 3600.0, 4 * 3600.0),
    ("4h to <1d", 4 * 3600.0, 86400.0),
    ("1d to 3d", 86400.0, 4 * 86400.0),
    ("4d to 7d", 4 * 86400.0, 8 * 86400.0),
    ("8d to 19d", 8 * 86400.0, 20 * 86400.0),
    ("20d+", 20 * 86400.0, float("inf")),
)

UNBUCKETED = "UNBUCKETED"
UNAVAILABLE = "UNAVAILABLE"


def edges_bucket(value: float, edges: tuple[float, ...]) -> str:
    """Label for `value` given configured, ascending `edges`. No edges => UNBUCKETED."""
    if not edges:
        return UNBUCKETED
    if value is None or pd.isna(value):
        return UNAVAILABLE
    e = sorted(edges)
    if value < e[0]:
        return f"< {e[0]:g}"
    for lo, hi in zip(e, e[1:]):
        if lo <= value < hi:
            return f"{lo:g} to < {hi:g}"
    return f">= {e[-1]:g}"


def holding_bucket(seconds: float, is_open: bool) -> str:
    if is_open:
        return "OPEN"
    if seconds is None or pd.isna(seconds):
        return UNAVAILABLE
    for label, lo, hi in HOLDING_BUCKETS:
        if lo <= seconds < hi:
            return label
    return UNAVAILABLE


def add_dimension_columns(positions: pd.DataFrame, config: PerformanceConfig) -> pd.DataFrame:
    """Adds the derived grouping columns used by the attribution dimensions."""
    p = positions.copy()
    if p.empty:
        for c in ("signal_bucket", "confidence_bucket", "forecast_vol_bucket", "holding_bucket", "version", "regime|asset", "regime|strategy"):
            p[c] = pd.Series(dtype=object)
        return p
    p["signal_bucket"] = [edges_bucket(v, config.signal_strength_edges) for v in p["signal_strength"]]
    p["confidence_bucket"] = [edges_bucket(v, config.confidence_edges) for v in p["confidence"]]
    p["forecast_vol_bucket"] = [edges_bucket(v, config.forecast_vol_edges) for v in p["forecast_vol"]]
    p["holding_bucket"] = [holding_bucket(s, o) for s, o in zip(p["holding_seconds"], p["holding_is_open"])]
    # A missing label is reported as its own explicit group, never dropped and never merged into another.
    for col in ("regime_at_entry", "model_version", "strategy_version", "ticker", "asset_class", "direction"):
        p[col] = p[col].astype(object).where(p[col].notna(), "UNKNOWN").astype(str)
    p["exit_reason"] = p["exit_reason"].astype(object).where(p["exit_reason"].notna(), None)
    p["exit_reason"] = [er if er is not None else ("NOT_CLOSED" if st != "CLOSED" else "UNKNOWN") for er, st in zip(p["exit_reason"], p["status"])]
    p["version"] = p["strategy_version"].astype(str) + " / " + p["model_version"].astype(str)
    p["regime|asset"] = p["regime_at_entry"].astype(str) + " | " + p["ticker"].astype(str)
    p["regime|strategy"] = p["regime_at_entry"].astype(str) + " | " + p["strategy_version"].astype(str)
    return p


@dataclass
class AttributionRow:
    group: str
    position_count: int
    closed_count: int
    open_count: int
    net_pnl: float
    realized_net: float
    unrealized_net: float
    gross_pnl_mid: float
    fees: float
    slippage: float
    return_contribution: float | None  # net_pnl / initial equity (additive across groups)
    share_of_total_pnl: float | None  # None unless portfolio total P&L > 0 (a share of a non-positive total is misleading)
    win_rate: MetricResult
    profit_factor: MetricResult
    average_trade: MetricResult
    mean_trade_return: MetricResult
    capital_used: float | None  # sum of entry notional (entry fill price x quantity x multiplier) of positions in the group
    capital_efficiency: float | None  # net_pnl / capital_used
    sharpe: MetricResult
    volatility: MetricResult
    max_sleeve_drawdown: float | None
    drawdown_window_contribution: float | None
    exposure: float | None = None
    low_sample: bool = True
    note: str = ""


@dataclass
class AttributionTable:
    dimension: str
    rows: list[AttributionRow]
    portfolio_total_pnl: float | None
    total_net_pnl: float
    difference: float | None
    reconciles: bool | None
    tolerance: float
    warnings: list[str] = field(default_factory=list)

    def by_group(self) -> dict[str, AttributionRow]:
        return {r.group: r for r in self.rows}


def group_pnl_paths(
    positions: pd.DataFrame, legs: pd.DataFrame, marks: pd.DataFrame, daily: pd.DataFrame, group_col: str, market_tz: str,
) -> pd.DataFrame:
    """Cumulative net P&L per group at each day's last portfolio snapshot
    (rows: market-local date; columns: group). See module docstring."""
    dates = daily.index
    if positions.empty or len(dates) == 0:
        return pd.DataFrame(index=dates)
    key_to_group = positions.set_index("position_key")[group_col].astype(str)
    groups = sorted(key_to_group.unique())
    realized = pd.DataFrame(0.0, index=dates, columns=groups)
    if len(legs):
        lg = legs.copy()
        lg["group"] = lg["entry_candidate_id"].map(key_to_group)
        lg = lg[lg["group"].notna()]
        ldates = local_date(lg["created_at"].reset_index(drop=True), market_tz)
        pos = np.searchsorted(dates.to_numpy(), ldates.to_numpy(), side="left")  # legs on a non-snapshot day roll to the next snapshot day
        pos = np.minimum(pos, len(dates) - 1)
        for g, amt, p_ in zip(lg["group"].to_numpy(), lg["realized_pnl"].to_numpy(dtype=float), pos):
            realized.iat[p_, realized.columns.get_loc(g)] += amt
    cum_realized = realized.cumsum()
    unreal = pd.DataFrame(0.0, index=dates, columns=groups)
    if len(marks):
        ts_to_date = dict(zip(daily["last_timestamp"], dates))
        mk = marks[marks["timestamp"].isin(list(ts_to_date))].copy()
        mk["group"] = mk["entry_candidate_id"].map(key_to_group)
        mk = mk[mk["group"].notna()]
        mk["date"] = mk["timestamp"].map(ts_to_date)
        agg = mk.groupby(["date", "group"])["unrealized_pnl"].sum()
        for (d, g), v in agg.items():
            unreal.at[d, g] = float(v)
    return cum_realized + unreal


def _sleeve_series(cum: pd.Series, prev_equity: pd.Series) -> pd.Series:
    daily_pnl = cum.diff()
    daily_pnl.iloc[0] = cum.iloc[0]
    return daily_pnl / prev_equity


def attribute(
    positions: pd.DataFrame,
    dimension: str,
    group_col: str,
    daily: pd.DataFrame,
    initial_equity: float | None,
    portfolio_total_pnl: float | None,
    config: PerformanceConfig,
    paths: pd.DataFrame | None = None,
    expected_groups: tuple[str, ...] = (),
    dd_window: tuple[pd.Timestamp | None, pd.Timestamp] | None = None,
    exposure: dict[str, float] | None = None,
) -> AttributionTable:
    cfg: MetricConfig = config.metrics
    tol = cfg.reconciliation_tolerance
    p = positions
    groups = list(dict.fromkeys(list(p[group_col].astype(str).unique()) if len(p) else []))
    for g in expected_groups:
        if g not in groups:
            groups.append(g)
    groups = sorted(groups)

    prev_equity = None
    if len(daily) and initial_equity:
        prev_equity = daily["equity"].shift(1)
        prev_equity.iloc[0] = initial_equity

    rows: list[AttributionRow] = []
    for g in groups:
        sub = p[p[group_col].astype(str) == g] if len(p) else p
        closed = sub[sub["status"] == "CLOSED"] if len(sub) else sub
        net_pnl = float(sub["net_pnl"].sum()) if len(sub) else 0.0
        tm = m.trade_metrics(closed["realized_net"] if len(closed) else pd.Series(dtype=float),
                             closed["holding_seconds"] if len(closed) else None, cfg, period=f"{dimension}={g}")
        avg_trade = (m.ok(float(closed["realized_net"].mean()), f"{dimension}={g}", len(closed), "Mean net P&L per closed position in the group.")
                     if len(closed) else insufficient(f"{dimension}={g}", 0, "Mean net P&L per closed position in the group.", 1))
        rets = closed["return_pct"].dropna() if len(closed) else pd.Series(dtype=float)
        mean_ret = (m.ok(float(rets.mean()), f"{dimension}={g}", len(rets), "Mean of per-position net return (realized net / closed entry notional).")
                    if len(rets) else insufficient(f"{dimension}={g}", 0, "Mean of per-position net return (realized net / closed entry notional).", 1))
        cap = float(sub["entry_notional"].sum()) if len(sub) and sub["entry_notional"].notna().any() else None
        sharpe = insufficient(f"{dimension}={g}", 0, m.M_SHARPE + " (sleeve contribution return)", cfg.min_obs_risk_adjusted)
        vol = insufficient(f"{dimension}={g}", 0, m.M_ANN_VOL + " (sleeve contribution return)", cfg.min_obs_volatility)
        max_dd = None
        dd_contrib = None
        if paths is not None and g in paths.columns and len(paths) and prev_equity is not None:
            cum = paths[g]
            rr = _sleeve_series(cum, prev_equity)
            sharpe = m.sharpe(rr, cfg)
            vol = m.daily_return_stats(rr, cfg)["annualized_volatility"]
            curve = initial_equity + cum
            peak = np.maximum.accumulate(np.concatenate([[initial_equity], curve.to_numpy()]))[1:]
            max_dd = float((curve.to_numpy() / peak - 1).min())
            if dd_window is not None:
                peak_d, trough_d = dd_window
                start = float(cum.loc[peak_d]) if peak_d is not None and peak_d in cum.index else 0.0
                if trough_d in cum.index:
                    dd_contrib = float(cum.loc[trough_d]) - start
        rows.append(AttributionRow(
            group=g, position_count=len(sub), closed_count=len(closed), open_count=int((sub["status"] != "CLOSED").sum()) if len(sub) else 0,
            net_pnl=net_pnl, realized_net=float(sub["realized_net"].sum()) if len(sub) else 0.0,
            unrealized_net=float(sub["unrealized_net"].sum()) if len(sub) else 0.0,
            gross_pnl_mid=float(sub["gross_pnl_mid"].sum()) if len(sub) else 0.0,
            fees=float(sub["fees"].sum()) if len(sub) else 0.0, slippage=float(sub["slippage"].sum()) if len(sub) else 0.0,
            return_contribution=net_pnl / initial_equity if initial_equity else None,
            share_of_total_pnl=net_pnl / portfolio_total_pnl if portfolio_total_pnl and portfolio_total_pnl > 0 else None,
            win_rate=tm["win_rate"], profit_factor=tm["profit_factor"], average_trade=avg_trade, mean_trade_return=mean_ret,
            capital_used=cap, capital_efficiency=(net_pnl / cap if cap else None), sharpe=sharpe, volatility=vol,
            max_sleeve_drawdown=max_dd, drawdown_window_contribution=dd_contrib,
            exposure=(exposure or {}).get(g), low_sample=len(closed) < cfg.min_trades_distribution,
            note="" if len(sub) else "no positions in this group (P&L is 0 by absence of trades, not missing data)",
        ))
    total = float(sum(r.net_pnl for r in rows))
    diff = (portfolio_total_pnl - total) if portfolio_total_pnl is not None else None
    tol_eff = tol + 0.005 * float(positions["quantity_open"].gt(0).sum() if len(positions) else 0)
    return AttributionTable(
        dimension=dimension, rows=rows, portfolio_total_pnl=portfolio_total_pnl, total_net_pnl=total, difference=diff,
        reconciles=(abs(diff) <= tol_eff) if diff is not None else None, tolerance=tol_eff,
        warnings=[f"{r.group}: fewer than {cfg.min_trades_distribution} closed trades; statistics are low-sample" for r in rows if r.closed_count and r.low_sample],
    )
