"""Daily portfolio snapshot (Phase 6, spec section 19).

Builds the structured end-of-day snapshot dict -- does **not** call
`apex.execution.base44_webhook.send_portfolio_update` itself. That
function posts to the SAME Base44 endpoint APEX-V1's real daily job
(`scripts/prospective_daily_job.py`) already uses for the real Alpaca
paper account. Auto-wiring this simulated intraday portfolio's snapshot
into that same call would conflate two different portfolios' data on one
external dashboard (V1's real track record vs. this phase's simulated
one) -- a real design risk, not a detail to silently resolve. This module
stops at producing the snapshot; sending it anywhere (a separate Base44
"app"/endpoint dedicated to the intraday engine, or the same one with
clear labeling) is a decision for the user to make explicitly, consistent
with spec section 19's own "Base44 remains a reporting destination, not
source of trading truth" and this project's standing discipline of never
silently wiring up an external side effect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


from apex.intraday.exit_engine import ExitAuditRecord
from apex.intraday.portfolio_events import PortfolioEvent
from apex.intraday.portfolio_state import PortfolioState
from apex.intraday.position_registry import PositionRegistry


@dataclass(frozen=True)
class DailySnapshot:
    date: str
    portfolio_equity: float
    cash: float
    gross_exposure: float
    net_exposure: float
    daily_pnl: float
    total_pnl: float
    drawdown: float
    open_positions: list[dict[str, Any]]
    closed_trades: list[dict[str, Any]]
    etf_exposure: float
    options_exposure: float
    risk_events: list[str]
    blocked_entries: int
    risk_halts: list[str]
    strategy_versions: list[str] = field(default_factory=list)
    system_version: str = "APEX-INTRADAY-V1-PHASE6"
    # Added in Phase 7: structured performance section (apex.performance.daily.DailyPerformance as a dict),
    # None when the caller did not run the performance engine. Additive; no existing field changed.
    performance: dict[str, Any] | None = None
    # Added in Phase 9: exactly which session / versions produced this snapshot (recorded at creation, never inferred later), and the
    # structured daily operational summary (apex.ops.daily_summary). Both optional and additive.
    provenance: dict[str, str] | None = None
    operational: dict[str, Any] | None = None


def build_daily_snapshot(
    date: str,
    portfolio_state: PortfolioState,
    position_registry: PositionRegistry,
    closed_trades: list[ExitAuditRecord],
    events: list[PortfolioEvent],
    strategy_versions: list[str] | None = None,
    performance: dict[str, Any] | None = None,
    provenance: dict[str, str] | None = None,
    operational: dict[str, Any] | None = None,
) -> DailySnapshot:
    from apex.intraday.portfolio_events import PortfolioEventType

    open_positions = [
        {
            "ticker": p.ticker, "asset_class": p.asset_class, "direction": p.direction, "quantity": p.quantity,
            "entry_price": p.entry_price, "realized_pnl": p.realized_pnl,
        }
        for p in position_registry.open_positions()
    ]
    closed = [
        {
            "ticker": t.ticker, "entry_signal": t.entry_signal, "exit_signal": t.exit_signal,
            "realized_pnl": t.realized_pnl, "return_pct": t.return_pct, "exit_reason": t.exit_reason,
            "holding_period_seconds": t.holding_period_seconds,
        }
        for t in closed_trades
    ]
    risk_events = [e.event_id for e in events if e.event_type in (PortfolioEventType.RISK_WARNING, PortfolioEventType.RISK_BLOCKED)]
    blocked_entries = sum(1 for e in events if e.event_type == PortfolioEventType.ALLOCATION_REJECTED)
    risk_halts = [e.event_id for e in events if e.event_type == PortfolioEventType.PORTFOLIO_RISK_HALT]

    return DailySnapshot(
        date=date, portfolio_equity=portfolio_state.equity, cash=portfolio_state.cash,
        gross_exposure=portfolio_state.gross_exposure, net_exposure=portfolio_state.net_exposure,
        daily_pnl=portfolio_state.daily_pnl, total_pnl=portfolio_state.total_pnl, drawdown=portfolio_state.drawdown,
        open_positions=open_positions, closed_trades=closed, etf_exposure=portfolio_state.etf_exposure,
        options_exposure=portfolio_state.options_exposure, risk_events=risk_events, blocked_entries=blocked_entries,
        risk_halts=risk_halts, strategy_versions=strategy_versions or [], performance=performance,
        provenance=provenance, operational=operational,
    )
