"""Persistent storage for the exit pipeline (Phase 5, spec section 29).
CSV-backed and deduplicated, reusing apex.intraday.store.append_dedup.

ExitOrders/ExitFills reuse apex.intraday.entry_store's existing
append_paper_order/append_paper_fill functions directly (PaperOrder/Fill
are generic -- nothing about them is entry-specific), just against a
different file path -- not duplicated here. PositionState reuses Phase
3's PositionStateChanges table (apex.intraday.signal_store). This module
adds only what's genuinely new: ExitCandidates, ExitEvents, and the
intraday engine's own ClosedTrades ledger (the exit-side complement to
apex.intraday.entry_store's TradeLedger; still entirely separate from
apex.execution.prospective_ledger).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apex.intraday.exit_engine import ExitAuditRecord
from apex.intraday.exit_events import ExitEvent, ExitEventType
from apex.intraday.store import append_dedup, provenance_columns

EXIT_EVENT_KEY_COLUMNS = ["event_id"]
EXIT_CANDIDATE_KEY_COLUMNS = ["event_id"]
CLOSED_TRADE_KEY_COLUMNS = ["position_id", "candidate_id"]


def append_exit_events(path: Path, events: list[ExitEvent]) -> int:
    rows = [{
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "event_id": e.event_id, "event_type": e.event_type.value, "ticker": e.ticker,
        "position_id": e.position_id, "timestamp": e.timestamp.isoformat(),
        "strategy_version": e.strategy_version, "model_version": e.model_version, "reason": e.reason,
        "data": str(e.data),
    } for e in events]
    return append_dedup(path, rows, EXIT_EVENT_KEY_COLUMNS)


def load_exit_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at", "timestamp"])


def append_exit_candidates(path: Path, events: list[ExitEvent]) -> int:
    """Persists one row per EXIT_CANDIDATE event (spec section 29's
    ExitCandidates entity) -- a lightweight, transient record of a
    detected exit opportunity; its subsequent lifecycle (validating,
    approved, submitted, filled) is the reused PaperOrder/OrderStatus's
    own progression (apex.intraday.entry_store.append_paper_order against
    the exit-orders path), not re-tracked separately here.
    """
    rows = [{
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "event_id": e.event_id, "ticker": e.ticker, "position_id": e.position_id,
        "timestamp": e.timestamp.isoformat(), "strategy_version": e.strategy_version,
        "model_version": e.model_version, "reason": e.reason,
    } for e in events if e.event_type == ExitEventType.EXIT_CANDIDATE]
    return append_dedup(path, rows, EXIT_CANDIDATE_KEY_COLUMNS)


def load_exit_candidates(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at", "timestamp"])


def append_closed_trade(path: Path, audit: ExitAuditRecord, provenance: dict | None = None) -> int:
    row = {
        "position_id": audit.position_id, "candidate_id": audit.candidate_id,
        "entry_candidate_id": audit.entry_candidate_id, "created_at": audit.timestamp.isoformat(),
        "market_timestamp": audit.market_timestamp.isoformat(), "evaluation_timestamp": audit.evaluation_timestamp.isoformat(),
        "ticker": audit.ticker, "asset_class": audit.asset_class, "strategy_version": audit.strategy_version,
        "model_version": audit.model_version, "entry_signal": audit.entry_signal, "exit_signal": audit.exit_signal,
        "entry_regime": audit.entry_regime, "exit_regime": audit.exit_regime, "entry_price": audit.entry_price,
        "exit_price": audit.exit_price, "quantity_exited": audit.quantity_exited, "remaining_quantity": audit.remaining_quantity,
        "spread": audit.spread, "slippage": audit.slippage, "fees": audit.fees, "realized_pnl": audit.realized_pnl,
        "gross_pnl": audit.gross_pnl, "return_pct": audit.return_pct, "holding_period_seconds": audit.holding_period_seconds,
        "peak_unrealized_pnl": audit.peak_unrealized_pnl, "max_favorable_excursion": audit.max_favorable_excursion,
        "max_adverse_excursion": audit.max_adverse_excursion, "exit_reason": audit.exit_reason,
        "execution_model": audit.execution_model,
        "direction": audit.direction, "contract_multiplier": audit.contract_multiplier,
        "dte_at_exit": audit.dte_at_exit, "iv_at_exit": audit.iv_at_exit, "delta_at_exit": audit.delta_at_exit, **provenance_columns(provenance),
    }
    return append_dedup(path, [row], CLOSED_TRADE_KEY_COLUMNS)


def load_closed_trades(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at", "market_timestamp", "evaluation_timestamp"])
