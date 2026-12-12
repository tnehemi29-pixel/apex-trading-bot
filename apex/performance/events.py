"""Performance event log (spec section 24).

Events are DERIVED deterministically from the persisted history (same input
=> same events, same ids), so re-running an evaluation never duplicates
records (`append_performance_events` dedups on event_id). Every event is a
LOG RECORD; only PERFORMANCE_ANOMALY carries `alert=True`. An unfavorable
metric (a new drawdown low, a worst trade, a month low) is recorded as
information, never escalated to an alert.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pandas as pd

from apex.execution.prospective_evaluation import MILESTONES
from apex.intraday.store import append_dedup
from apex.performance import metrics as m
from apex.performance.common import IntegrityIssue, PerformanceConfig

PERFORMANCE_EVENT_KEY_COLUMNS = ["event_id"]


class PerformanceEventType(str, Enum):
    NEW_EQUITY_HIGH = "NEW_EQUITY_HIGH"
    NEW_MAX_DRAWDOWN = "NEW_MAX_DRAWDOWN"
    DRAWDOWN_RECOVERY = "DRAWDOWN_RECOVERY"
    BEST_TRADE = "BEST_TRADE"
    WORST_TRADE = "WORST_TRADE"
    NEW_MONTH_HIGH = "NEW_MONTH_HIGH"
    NEW_MONTH_LOW = "NEW_MONTH_LOW"
    RISK_ADJUSTED_METRIC_UPDATED = "RISK_ADJUSTED_METRIC_UPDATED"
    PERFORMANCE_ANOMALY = "PERFORMANCE_ANOMALY"


@dataclass(frozen=True)
class PerformanceEvent:
    event_id: str
    event_type: PerformanceEventType
    timestamp: pd.Timestamp
    portfolio_id: str | None
    detail: str
    value: float | None = None
    alert: bool = False
    data: dict = field(default_factory=dict)


def _eid(kind: PerformanceEventType, portfolio_id: str | None, key: str) -> str:
    return hashlib.sha256(f"{kind.value}|{portfolio_id}|{key}".encode()).hexdigest()[:16]


def _ev(kind, pid, ts, key, detail, value=None, alert=False, **data) -> PerformanceEvent:
    return PerformanceEvent(_eid(kind, pid, key), kind, ts, pid, detail, value, alert, data)


def derive_events(
    daily: pd.DataFrame, positions: pd.DataFrame, drawdowns, issues: list[IntegrityIssue], config: PerformanceConfig,
    portfolio_id: str | None, initial_equity: float | None,
) -> list[PerformanceEvent]:
    events: list[PerformanceEvent] = []
    T = PerformanceEventType
    if len(daily):
        ts_of = lambda d: daily.loc[d, "last_timestamp"]  # noqa: E731
        running_high = initial_equity if initial_equity is not None else -float("inf")
        min_dd = 0.0
        month_hi: dict[str, float] = {}
        month_lo: dict[str, float] = {}
        month_n: dict[str, int] = {}
        for d, row in daily.iterrows():
            eq = float(row["equity"])
            if eq > running_high:
                events.append(_ev(T.NEW_EQUITY_HIGH, portfolio_id, ts_of(d), f"{d.date()}", f"new equity high {eq:,.2f}", eq))
                running_high = eq
            dd = float(row["drawdown"])
            if dd < min_dd:
                events.append(_ev(T.NEW_MAX_DRAWDOWN, portfolio_id, ts_of(d), f"{d.date()}", f"new maximum drawdown {dd:.4%}", dd))
                min_dd = dd
            mk = f"{d.year}-{d.month:02d}"
            month_n[mk] = month_n.get(mk, 0) + 1
            if month_n[mk] > 1:  # a first observation in a month cannot be a "new" high/low within it
                if eq > month_hi[mk]:
                    events.append(_ev(T.NEW_MONTH_HIGH, portfolio_id, ts_of(d), f"{d.date()}", f"new {mk} high {eq:,.2f}", eq))
                if eq < month_lo[mk]:
                    events.append(_ev(T.NEW_MONTH_LOW, portfolio_id, ts_of(d), f"{d.date()}", f"new {mk} low {eq:,.2f}", eq))
            month_hi[mk] = max(month_hi.get(mk, eq), eq)
            month_lo[mk] = min(month_lo.get(mk, eq), eq)
            ret = row["daily_return"]
            if pd.notna(ret) and abs(float(ret)) >= config.anomaly_return_threshold:
                events.append(_ev(T.PERFORMANCE_ANOMALY, portfolio_id, ts_of(d), f"return|{d.date()}",
                                  f"daily return {float(ret):+.2%} exceeds the anomaly threshold {config.anomaly_return_threshold:.0%}", float(ret), True))
        rets = daily["daily_return"].reset_index(drop=True)
        for ms in MILESTONES:
            if len(rets) >= ms:
                sub = rets.iloc[:ms]
                sh, so = m.sharpe(sub, config.metrics), m.sortino(sub, config.metrics)
                d = daily.index[ms - 1]
                events.append(_ev(T.RISK_ADJUSTED_METRIC_UPDATED, portfolio_id, ts_of(d), f"milestone|{ms}",
                                  f"{ms}-day milestone: Sharpe {sh.value if sh.available else sh.status.value}, Sortino {so.value if so.available else so.status.value}",
                                  sh.value if sh.available else None, milestone=ms))
    if drawdowns is not None:
        for ep in drawdowns.episodes:
            if ep.recovered and ep.recovery_timestamp is not None and ep.recovery_timestamp in daily.index:
                events.append(_ev(T.DRAWDOWN_RECOVERY, portfolio_id, daily.loc[ep.recovery_timestamp, "last_timestamp"],
                                  f"{ep.trough_timestamp}", f"recovered from {ep.drawdown:.4%} drawdown", ep.drawdown))
    closed = positions[positions["status"] == "CLOSED"].sort_values("exit_timestamp", kind="stable") if len(positions) else positions
    best, worst = None, None
    for _, r in closed.iterrows():
        pnl = float(r["realized_net"])
        if best is None or pnl > best:
            if best is not None or pnl > 0:
                events.append(_ev(T.BEST_TRADE, portfolio_id, r["exit_timestamp"], str(r["position_key"]), f"best trade so far {r['ticker']} {pnl:+,.2f}", pnl, ticker=r["ticker"]))
            best = pnl
        if worst is None or pnl < worst:
            if worst is not None or pnl < 0:
                events.append(_ev(T.WORST_TRADE, portfolio_id, r["exit_timestamp"], str(r["position_key"]), f"worst trade so far {r['ticker']} {pnl:+,.2f}", pnl, ticker=r["ticker"]))
            worst = pnl
    now = daily["last_timestamp"].iloc[-1] if len(daily) else pd.Timestamp.now(tz="UTC")
    for iss in issues:
        if iss.severity == "ERROR":
            events.append(_ev(T.PERFORMANCE_ANOMALY, portfolio_id, now, f"integrity|{iss.code}|{iss.detail}", f"data-integrity error {iss.code}: {iss.detail}", None, True))
    events.sort(key=lambda e: (e.timestamp, e.event_type.value, e.event_id))
    return events


def append_performance_events(path: Path, events: list[PerformanceEvent]) -> int:
    rows = [{
        "event_id": e.event_id, "event_type": e.event_type.value, "timestamp": e.timestamp.isoformat(), "portfolio_id": e.portfolio_id,
        "detail": e.detail, "value": e.value, "alert": e.alert,
    } for e in events]
    return append_dedup(path, rows, PERFORMANCE_EVENT_KEY_COLUMNS) if rows else 0


def load_performance_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])
