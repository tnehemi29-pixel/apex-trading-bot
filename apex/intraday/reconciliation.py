"""Phase 6: position/order/cash reconciliation (spec section 10).

Detects impossible states across `apex.intraday.capital.
PaperPortfolioLedger`, `apex.intraday.position_registry.PositionRegistry`,
and the order/fill history the caller (apex.intraday.portfolio_engine)
maintains. Never silently repairs anything -- a `ReconciliationResult`
with `ok=False` is a signal for the caller to enter a safe blocked state
(spec: "log a reconciliation error and place the affected subsystem into
a safe blocked state when appropriate"), not something this module fixes
on its own.

Some checks (cash reconstructed from cumulative fills) are deliberately
NOT re-implemented here even though spec section 10 lists "cash
inconsistent with fills" -- re-deriving exact notional history from
`PaperOrder`/`Fill` objects alone would mean duplicating the contract-
multiplier-aware arithmetic `apex.intraday.entry_engine`/`exit_engine`
already compute once (in `finalize_fill`/`finalize_exit`) and risk that
duplicate silently drifting out of sync with the original. Instead this
module checks the invariants that verifying `finalize_fill`/
`finalize_exit`'s OUTPUT actually holds needs: cash is finite, available
cash never exceeds total cash, and every reservation referenced by a
completed order has actually been released or finalized.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from apex.intraday.capital import PaperPortfolioLedger, ReservationStatus
from apex.intraday.order import OrderStatus, PaperOrder, is_terminal_order_status
from apex.intraday.position_registry import PositionRegistry


@dataclass(frozen=True)
class ReconciliationIssue:
    code: str
    detail: str


@dataclass(frozen=True)
class ReconciliationResult:
    ok: bool
    timestamp: pd.Timestamp
    issues: list[ReconciliationIssue] = field(default_factory=list)


def reconcile_portfolio(
    ledger: PaperPortfolioLedger, registry: PositionRegistry, orders: list[PaperOrder], now: pd.Timestamp,
) -> ReconciliationResult:
    issues: list[ReconciliationIssue] = []

    # Cash sanity.
    if not math.isfinite(ledger.cash):
        issues.append(ReconciliationIssue("CASH_NOT_FINITE", f"ledger.cash={ledger.cash!r}"))
    available = ledger.available_cash()
    if not math.isfinite(available):
        issues.append(ReconciliationIssue("AVAILABLE_CASH_NOT_FINITE", f"available_cash={available!r}"))
    elif available < -1e-6:
        issues.append(ReconciliationIssue("NEGATIVE_AVAILABLE_CASH", f"available_cash={available}"))
    elif available - ledger.cash > 1e-6:
        issues.append(ReconciliationIssue("AVAILABLE_EXCEEDS_TOTAL_CASH", f"available_cash={available} > cash={ledger.cash}"))

    # Every completed (terminal) order's reservation must not still be ACTIVE.
    seen_fill_ids: set[str] = set()
    filled_qty_by_ticker: dict[str, float] = {}
    for order in orders:
        if order.reservation_id and is_terminal_order_status(order.status):
            reservation = ledger.get_reservation(order.reservation_id) or ledger.get_quantity_reservation(order.reservation_id)
            if reservation is not None and reservation.status == ReservationStatus.ACTIVE:
                issues.append(ReconciliationIssue(
                    "RESERVED_CAPITAL_AFTER_COMPLETION",
                    f"order {order.order_id} is {order.status.value} but reservation {order.reservation_id} is still ACTIVE",
                ))

        if order.status in (OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED) and not order.fills:
            issues.append(ReconciliationIssue(
                "FILLED_ORDER_WITHOUT_FILLS", f"order {order.order_id} is {order.status.value} with no recorded fills",
            ))

        for fill in order.fills:
            if fill.fill_id in seen_fill_ids:
                issues.append(ReconciliationIssue("DUPLICATE_FILL", f"fill_id {fill.fill_id} recorded more than once"))
            seen_fill_ids.add(fill.fill_id)
            signed = fill.quantity if order.direction == "buy" else -fill.quantity
            filled_qty_by_ticker[order.ticker] = filled_qty_by_ticker.get(order.ticker, 0.0) + signed

    # Position <-> order history consistency. Best-effort: only meaningful
    # when `orders` is the complete history for the tickers involved (the
    # caller -- apex.intraday.portfolio_engine -- is responsible for that).
    for ticker, net_filled in filled_qty_by_ticker.items():
        ledger_qty = ledger.position_qty(ticker)
        if abs(ledger_qty - net_filled) > 1e-6:
            issues.append(ReconciliationIssue(
                "QUANTITY_MISMATCH", f"{ticker}: ledger position {ledger_qty} != net filled quantity {net_filled} from order history",
            ))
    for ticker, qty in ledger.positions.items():
        if qty != 0 and ticker not in filled_qty_by_ticker:
            issues.append(ReconciliationIssue("POSITION_WITHOUT_FILL", f"{ticker} has ledger position {qty} but no fill in the provided order history"))

    # Registry <-> ledger consistency (per-ticker; mirrors the check
    # apex.intraday.exit_engine already applies inline, restated here so a
    # standalone reconciliation pass catches it too).
    for record in registry.open_positions():
        ledger_qty = ledger.position_qty(record.ticker)
        if abs(abs(record.quantity) - abs(ledger_qty)) > 1e-6:
            issues.append(ReconciliationIssue(
                "POSITION_REGISTRY_MISMATCH", f"{record.ticker}: registry quantity {record.quantity} vs ledger quantity {ledger_qty}",
            ))
        if record.asset_class == "OPTION" and (not record.contract_multiplier or record.contract_multiplier <= 1.0):
            issues.append(ReconciliationIssue(
                "OPTIONS_MULTIPLIER_MISSING", f"{record.ticker} is OPTION but contract_multiplier={record.contract_multiplier!r}",
            ))

    return ReconciliationResult(ok=(len(issues) == 0), timestamp=now, issues=issues)
