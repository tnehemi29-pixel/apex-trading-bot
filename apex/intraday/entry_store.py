"""Persistent storage for the entry pipeline (Phase 4, spec section 31).
CSV-backed and deduplicated on write, matching apex.intraday.store /
apex.intraday.signal_store's existing convention (reuses `append_dedup`).

Entities: PaperOrders, PaperFills, ExecutionEvents, CapitalReservations,
TradeLedger (the intraday engine's OWN trade ledger -- entirely separate
from apex.execution.prospective_ledger, which belongs to APEX-V1's real
Alpaca paper account and is never written to by this module).
EntryCandidates and PositionState are intentionally not duplicated here:
they are Phase 3's OpportunityEvents and PositionStateChanges tables
(apex.intraday.signal_store), reused rather than re-implemented.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apex.intraday.capital import CapitalReservation
from apex.intraday.entry_engine import EntryAuditRecord
from apex.intraday.entry_events import EntryEvent
from apex.intraday.order import Fill, PaperOrder
from apex.intraday.store import append_dedup, provenance_columns

PAPER_ORDER_KEY_COLUMNS = ["order_id", "status"]
PAPER_FILL_KEY_COLUMNS = ["fill_id"]
EXECUTION_EVENT_KEY_COLUMNS = ["event_id"]
CAPITAL_RESERVATION_KEY_COLUMNS = ["reservation_id", "status"]
TRADE_LEDGER_KEY_COLUMNS = ["candidate_id"]


def append_paper_order(path: Path, order: PaperOrder, timestamp: pd.Timestamp, provenance: dict | None = None) -> int:
    row = {
        "created_at": timestamp.isoformat(),
        "order_id": order.order_id,
        "candidate_id": order.candidate_id,
        "ticker": order.ticker,
        "asset_class": order.asset_class,
        "strategy_id": order.strategy_id,
        "direction": order.direction,
        "quantity": order.quantity,
        "remaining_quantity": order.remaining_quantity,
        "submitted_timestamp": order.submitted_timestamp.isoformat(),
        "expected_price": order.expected_price,
        "execution_price": order.execution_price,
        "estimated_slippage": order.estimated_slippage,
        "fees": order.fees,
        "status": order.status.value,
        "reservation_id": order.reservation_id, **provenance_columns(provenance),
    }
    return append_dedup(path, [row], PAPER_ORDER_KEY_COLUMNS)


def load_paper_orders(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at", "submitted_timestamp"])


def append_paper_fill(path: Path, fill: Fill, provenance: dict | None = None) -> int:
    row = {
        "fill_id": fill.fill_id, "order_id": fill.order_id, "quantity": fill.quantity,
        "price": fill.price, "timestamp": fill.timestamp.isoformat(), **provenance_columns(provenance),
    }
    return append_dedup(path, [row], PAPER_FILL_KEY_COLUMNS)


def load_paper_fills(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])


def append_execution_events(path: Path, events: list[EntryEvent]) -> int:
    rows = [{
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "event_id": e.event_id, "event_type": e.event_type.value, "candidate_id": e.candidate_id,
        "ticker": e.ticker, "timestamp": e.timestamp.isoformat(),
        "data": str(e.data),
    } for e in events]
    return append_dedup(path, rows, EXECUTION_EVENT_KEY_COLUMNS)


def load_execution_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at", "timestamp"])


def append_capital_reservation(path: Path, reservation: CapitalReservation) -> int:
    row = {
        "reservation_id": reservation.reservation_id, "ticker": reservation.ticker,
        "amount": reservation.amount, "created_at": reservation.created_at.isoformat(),
        "status": reservation.status.value,
    }
    return append_dedup(path, [row], CAPITAL_RESERVATION_KEY_COLUMNS)


def load_capital_reservations(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at"])


def append_trade_ledger_entry(path: Path, audit: EntryAuditRecord, provenance: dict | None = None) -> int:
    """The intraday engine's own trade ledger -- one row per executed
    entry, keyed by candidate_id (one candidate produces exactly one
    ledger entry). Entirely separate from
    apex.execution.prospective_ledger (APEX-V1's real ledger); never
    reads or writes that file.
    """
    row = {
        "candidate_id": audit.candidate_id, "signal_id": audit.signal_id, "created_at": audit.timestamp.isoformat(),
        "market_timestamp": audit.market_timestamp.isoformat(), "evaluation_timestamp": audit.evaluation_timestamp.isoformat(),
        "ticker": audit.ticker, "asset_class": audit.asset_class, "strategy_version": audit.strategy_version,
        "model_version": audit.model_version, "regime": audit.regime, "signal": audit.signal,
        "confidence": audit.confidence, "risk_state": audit.risk_state, "portfolio_state": audit.portfolio_state,
        "position_size": audit.position_size, "expected_price": audit.expected_price, "fill_price": audit.fill_price,
        "spread": audit.spread, "slippage": audit.slippage, "fees": audit.fees,
        "execution_model": audit.execution_model, "reason": audit.reason,
        "caps_applied": str(audit.caps_applied),
        "direction": audit.direction, "contract_multiplier": audit.contract_multiplier,
        "forecast_vol": audit.forecast_vol, "option_symbol": audit.option_symbol, "underlying": audit.underlying,
        "expiration": audit.expiration.isoformat() if audit.expiration is not None else None,
        "strike": audit.strike, "option_type": audit.option_type, "dte_at_entry": audit.dte_at_entry,
        "iv_at_entry": audit.iv_at_entry, "delta_at_entry": audit.delta_at_entry, "requested_size": audit.requested_size, **provenance_columns(provenance),
    }
    return append_dedup(path, [row], TRADE_LEDGER_KEY_COLUMNS)


def load_trade_ledger(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["created_at", "market_timestamp", "evaluation_timestamp"])
