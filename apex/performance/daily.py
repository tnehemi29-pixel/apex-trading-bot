"""Daily report integration (spec section 26).

Builds the per-day performance section of the intraday engine's daily
wrap-up (`apex.intraday.daily_snapshot.DailySnapshot` carries it as its
optional `performance` field) and renders a concise text block suitable for
the existing automated email. Everything is read from a `PerformanceResult`,
i.e. from persisted records as of the requested day -- the report never
holds its own copy of any number, so it reconciles to the portfolio ledger by
construction (and the end-to-end test asserts that it does).

APEX-V1's own daily report (apex.execution.daily_report, real Alpaca paper
account) is a different portfolio and is deliberately NOT modified here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from apex.performance.common import jsonable
from apex.performance.engine import PerformanceResult
from apex.performance.equity_series import local_date


@dataclass
class DailyPerformance:
    date: str
    available: bool
    portfolio_equity: float | None = None
    daily_pnl: float | None = None
    cumulative_pnl: float | None = None
    daily_return: float | None = None
    cumulative_return: float | None = None
    drawdown: float | None = None
    gross_exposure: float | None = None
    net_exposure: float | None = None
    open_positions: list[dict] = field(default_factory=list)
    closed_trades: list[dict] = field(default_factory=list)  # exit fills that day (partial or full)
    benchmark_return: dict[str, float | None] = field(default_factory=dict)
    risk_events: list[str] = field(default_factory=list)
    top_contributors: list[dict] = field(default_factory=list)
    largest_detractors: list[dict] = field(default_factory=list)
    strategy_contribution: dict[str, float] = field(default_factory=dict)
    asset_contribution: dict[str, float] = field(default_factory=dict)
    asset_class_contribution: dict[str, float] = field(default_factory=dict)
    data_quality: list[str] = field(default_factory=list)
    note: str = ""


def _day_contrib(result: PerformanceResult, dim: str, d: pd.Timestamp) -> dict[str, float]:
    paths = result.group_paths.get(dim)
    if paths is None or d not in paths.index:
        return {}
    pos = paths.index.get_loc(d)
    today = paths.iloc[pos]
    prev = paths.iloc[pos - 1] if pos > 0 else 0.0
    delta = today - prev
    return {str(k): float(v) for k, v in delta.items()}


def build_daily_performance(result: PerformanceResult, date: str | pd.Timestamp, risk_events: list[str] | None = None) -> DailyPerformance:
    d = pd.Timestamp(date).normalize()
    daily = result.equity.daily
    if d not in daily.index:
        return DailyPerformance(date=str(d.date()), available=False, note="no persisted portfolio snapshot for this market-local date")
    row = daily.loc[d]
    initial = result.initial_equity
    out = DailyPerformance(
        date=str(d.date()), available=True, portfolio_equity=float(row["equity"]), daily_pnl=float(row["daily_pnl"]),
        cumulative_pnl=float(row["equity"] - initial) if initial is not None else None, daily_return=float(row["daily_return"]),
        cumulative_return=float(row["cumulative_return"]), drawdown=float(row["drawdown"]), gross_exposure=float(row["gross_exposure"]),
        net_exposure=float(row["net_exposure"]),
    )
    marks = result.marks
    if len(marks):
        open_rows = marks[marks["timestamp"] == row["last_timestamp"]]
        out.open_positions = [{
            "ticker": r["ticker"], "asset_class": r["asset_class"], "direction": r["direction"], "quantity": float(r["quantity"]),
            "unrealized_pnl": float(r["unrealized_pnl"]),
        } for _, r in open_rows.iterrows()]
    if len(result.legs):
        lg = result.legs.copy()
        lg["date"] = local_date(lg["created_at"].reset_index(drop=True), result.config.market_tz).to_numpy()
        day_legs = lg[lg["date"] == d]
        info = result.positions.set_index("position_key") if len(result.positions) else pd.DataFrame()
        out.closed_trades = [{
            "ticker": info.loc[r["entry_candidate_id"], "ticker"] if r["entry_candidate_id"] in info.index else None,
            "realized_net": float(r["realized_pnl"]),
            "position_status": info.loc[r["entry_candidate_id"], "status"] if r["entry_candidate_id"] in info.index else None,
        } for _, r in day_legs.iterrows()]
    for name, rets in result.benchmark_returns.items():
        out.benchmark_return[name] = float(rets.loc[d]) if d in rets.index else None
    for name in result.config.benchmark_names:
        out.benchmark_return.setdefault(name, None)

    out.strategy_contribution = _day_contrib(result, "strategy", d)
    out.asset_contribution = _day_contrib(result, "asset", d)
    out.asset_class_contribution = _day_contrib(result, "asset_class", d)
    ranked = sorted(out.asset_contribution.items(), key=lambda kv: (-kv[1], kv[0]))
    out.top_contributors = [{"asset": k, "pnl": v} for k, v in ranked if v > 0][:3]
    out.largest_detractors = [{"asset": k, "pnl": v} for k, v in sorted(ranked, key=lambda kv: (kv[1], kv[0])) if v < 0][:3]

    def _event_day(e) -> pd.Timestamp:
        return local_date(pd.Series([e.timestamp]), result.config.market_tz).iloc[0]

    notable = [e for e in result.events if (e.alert or e.event_type.value == "NEW_MAX_DRAWDOWN") and _event_day(e) == d]
    out.risk_events = list(risk_events or []) + [f"{e.event_type.value}: {e.detail}" for e in notable]
    out.data_quality = [f"{i.code}: {i.detail}" for i in result.issues if i.severity == "ERROR"]
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.2%}"


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+,.2f}"


def render_daily_text(dp: DailyPerformance) -> str:
    if not dp.available:
        return f"## Performance — {dp.date}\n- unavailable: {dp.note}"
    lines = [
        f"## Performance — {dp.date} (SIMULATED intraday paper portfolio)",
        f"- Equity: ${dp.portfolio_equity:,.2f}   Daily P&L: {_usd(dp.daily_pnl)} ({_pct(dp.daily_return)})   "
        f"Cumulative P&L: {_usd(dp.cumulative_pnl)} ({_pct(dp.cumulative_return)})",
        f"- Drawdown: {_pct(dp.drawdown)}   Gross exposure: ${dp.gross_exposure:,.2f}   Net exposure: ${dp.net_exposure:,.2f}",
        f"- Open positions: {len(dp.open_positions)}   Exit fills today: {len(dp.closed_trades)}",
    ]
    for name, r in sorted(dp.benchmark_return.items()):
        lines.append(f"- Benchmark {name} day return: {_pct(r) if r is not None else 'n/a (no benchmark close for this date)'}")
    if dp.strategy_contribution:
        lines.append("- Strategy contribution: " + ", ".join(f"{k} {_usd(v)}" for k, v in sorted(dp.strategy_contribution.items())))
    if dp.asset_class_contribution:
        lines.append("- ETF/options contribution: " + ", ".join(f"{k} {_usd(v)}" for k, v in sorted(dp.asset_class_contribution.items())))
    if dp.top_contributors:
        lines.append("- Top contributors: " + ", ".join(f"{c['asset']} {_usd(c['pnl'])}" for c in dp.top_contributors))
    if dp.largest_detractors:
        lines.append("- Largest detractors: " + ", ".join(f"{c['asset']} {_usd(c['pnl'])}" for c in dp.largest_detractors))
    if dp.risk_events:
        lines.append("- Risk events: " + "; ".join(dp.risk_events))
    if dp.data_quality:
        lines.append("- DATA QUALITY: " + "; ".join(dp.data_quality))
    return "\n".join(lines)


def daily_performance_dict(dp: DailyPerformance) -> dict:
    return jsonable(dp)
