"""Persistent storage for portfolio-level state (Phase 6, spec section 18).
CSV-backed and deduplicated, reusing apex.intraday.store.append_dedup --
the same convention every prior phase's persistence module uses. Does not
touch or restructure any Phase 1-5 table.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apex.intraday.capital_allocator import AllocationDecision
from apex.intraday.portfolio_events import PortfolioEvent
from apex.intraday.portfolio_state import PortfolioState
from apex.intraday.reconciliation import ReconciliationResult
from apex.intraday.risk_engine import RiskDecision
from apex.intraday.store import append_dedup, provenance_columns

PORTFOLIO_STATE_KEY_COLUMNS = ["portfolio_id", "timestamp"]
PORTFOLIO_EVENT_KEY_COLUMNS = ["event_id"]
ALLOCATION_DECISION_KEY_COLUMNS = ["candidate_id"]
RISK_DECISION_KEY_COLUMNS = ["ticker", "timestamp"]
RECONCILIATION_KEY_COLUMNS = ["timestamp"]
POSITION_SNAPSHOT_KEY_COLUMNS = ["portfolio_id", "timestamp", "ticker"]


def append_portfolio_state(path: Path, state: PortfolioState, provenance: dict | None = None) -> int:
    row = {
        "portfolio_id": state.portfolio_id, "timestamp": state.timestamp.isoformat(), "cash": state.cash,
        "reserved_cash": state.reserved_cash, "available_cash": state.available_cash,
        "gross_exposure": state.gross_exposure, "net_exposure": state.net_exposure, "equity": state.equity,
        "unrealized_pnl": state.unrealized_pnl, "realized_pnl": state.realized_pnl, "total_pnl": state.total_pnl,
        "daily_pnl": state.daily_pnl, "peak_equity": state.peak_equity, "drawdown": state.drawdown,
        "open_position_count": state.open_position_count, "long_exposure": state.long_exposure,
        "short_exposure": state.short_exposure, "options_exposure": state.options_exposure,
        "etf_exposure": state.etf_exposure, "risk_state": state.risk_state.value,
        "trading_state": state.trading_state.value,
        "market_timestamp": state.market_timestamp.isoformat() if state.market_timestamp is not None else None, **provenance_columns(provenance),
    }
    return append_dedup(path, [row], PORTFOLIO_STATE_KEY_COLUMNS)


def load_portfolio_states(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])


def append_portfolio_events(path: Path, events: list[PortfolioEvent], provenance: dict | None = None) -> int:
    rows = [{
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(), "event_id": e.event_id, "event_type": e.event_type.value,
        "timestamp": e.timestamp.isoformat(), "evaluation_timestamp": e.evaluation_timestamp.isoformat(),
        "market_timestamp": e.market_timestamp.isoformat() if e.market_timestamp is not None else None,
        "portfolio_id": e.portfolio_id, "symbol": e.symbol, "strategy_id": e.strategy_id,
        "reason_codes": ",".join(e.reason_codes), "payload": str(e.payload), "system_version": e.system_version, **provenance_columns(provenance),
    } for e in events]
    return append_dedup(path, rows, PORTFOLIO_EVENT_KEY_COLUMNS)


def load_portfolio_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at", "timestamp", "evaluation_timestamp", "market_timestamp"])


def append_allocation_decisions(path: Path, decisions: list[AllocationDecision], timestamp: pd.Timestamp) -> int:
    rows = [{
        "created_at": timestamp.isoformat(), "candidate_id": d.candidate_id, "ticker": d.ticker,
        "approved": d.approved, "requested_value": d.requested_value, "approved_value": d.approved_value,
        "rejected_value": d.rejected_value, "reason_codes": ",".join(c.value for c in d.reason_codes),
        "projected_cash": d.projected_cash, "projected_exposure": d.projected_exposure,
    } for d in decisions]
    return append_dedup(path, rows, ALLOCATION_DECISION_KEY_COLUMNS)


def load_allocation_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at"])


def append_risk_decision(path: Path, ticker: str, decision: RiskDecision, timestamp: pd.Timestamp) -> int:
    row = {
        "ticker": ticker, "timestamp": timestamp.isoformat(), "approved": decision.approved,
        "reason_codes": ",".join(c.value for c in decision.reason_codes),
        "warnings": ",".join(c.value for c in decision.warnings), "current_exposure": decision.current_exposure,
        "projected_exposure": decision.projected_exposure, "requested_exposure": decision.requested_exposure,
        "limits_triggered": ",".join(decision.limits_triggered),
    }
    return append_dedup(path, [row], RISK_DECISION_KEY_COLUMNS)


def load_risk_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])


def append_reconciliation_result(path: Path, result: ReconciliationResult) -> int:
    row = {
        "timestamp": result.timestamp.isoformat(), "ok": result.ok,
        "issue_codes": ",".join(i.code for i in result.issues),
        "issue_details": " | ".join(i.detail for i in result.issues),
    }
    return append_dedup(path, [row], RECONCILIATION_KEY_COLUMNS)


def load_reconciliation_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])


def append_position_snapshots(path: Path, state: PortfolioState, provenance: dict | None = None) -> int:
    """One row per open position per portfolio snapshot (Phase 7): the
    per-position detail apex.performance needs to attribute unrealized P&L.
    """
    rows = [{
        "portfolio_id": state.portfolio_id, "timestamp": state.timestamp.isoformat(), "ticker": p.ticker,
        "asset_class": p.asset_class, "strategy_version": p.strategy_version, "direction": p.direction,
        "quantity": p.quantity, "contract_multiplier": p.contract_multiplier, "entry_price": p.entry_price,
        "mark_price": p.mark_price, "market_value": p.market_value, "unrealized_pnl": p.unrealized_pnl,
        "remaining_entry_fees": p.remaining_entry_fees, "entry_candidate_id": p.entry_candidate_id, **provenance_columns(provenance),
    } for p in state.positions]
    return append_dedup(path, rows, POSITION_SNAPSHOT_KEY_COLUMNS)


def load_position_snapshots(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])
