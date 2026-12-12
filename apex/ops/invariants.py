"""Reconciliation invariants (Phase 9, section 30) and research-integrity invariants (section 31).

Accounting conventions (documented, from Phases 4-7): float arithmetic with money rounded to the cent in
`PortfolioState`; equity = cash + long exposure - short exposure (a short is a liability);
unrealized P&L is net of remaining entry fees; realized P&L is net of exit fees and the exited share of entry fees.
Hence the tolerances below are cents-scale, not exact-zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TOL = 0.05  # dollars: portfolio money fields are rounded to the cent; allow a few cents of accumulated rounding


@dataclass(frozen=True)
class InvariantViolation:
    code: str
    detail: str


def check_accounting(engine, state, tol: float = TOL) -> list[InvariantViolation]:
    v: list[InvariantViolation] = []
    if abs(state.equity - (state.cash + state.long_exposure - state.short_exposure)) > tol:
        v.append(InvariantViolation("EQUITY_IDENTITY", f"equity {state.equity} != cash {state.cash} + long {state.long_exposure} - short {state.short_exposure}"))
    if state.reserved_cash < -tol:
        v.append(InvariantViolation("RESERVED_CASH_NEGATIVE", f"reserved_cash {state.reserved_cash}"))
    if state.available_cash < -tol:
        v.append(InvariantViolation("AVAILABLE_CASH_NEGATIVE", f"available_cash {state.available_cash}"))
    if abs(state.available_cash - (state.cash - state.reserved_cash)) > tol:
        v.append(InvariantViolation("AVAILABLE_CASH_IDENTITY", f"available {state.available_cash} != cash {state.cash} - reserved {state.reserved_cash}"))
    if abs((state.realized_pnl + state.unrealized_pnl) - state.total_pnl) > tol:
        v.append(InvariantViolation("PNL_DECOMPOSITION", f"realized {state.realized_pnl} + unrealized {state.unrealized_pnl} != total {state.total_pnl}"))
    return v


def check_pnl_reconciles_to_equity(state, initial_cash: float, tol: float = TOL) -> list[InvariantViolation]:
    """closed-trade P&L + open-position P&L == portfolio P&L == equity - initial capital (Phase 7 accounting convention)."""
    if abs((state.equity - initial_cash) - (state.realized_pnl + state.unrealized_pnl)) > tol:
        return [InvariantViolation("PNL_RECONCILES_TO_EQUITY", f"equity - initial {state.equity - initial_cash:.2f} != realized+unrealized {state.realized_pnl + state.unrealized_pnl:.2f}")]
    return []


def check_orders_fills_positions(engine) -> list[InvariantViolation]:
    """Every fill maps to an order; every open position maps to a filled entry order whose fills add up to its original quantity."""
    v: list[InvariantViolation] = []
    orders = {o.order_id: o for o in engine.order_history}
    seen_fills: set[str] = set()
    for o in engine.order_history:
        for f in o.fills:
            if f.order_id != o.order_id:
                v.append(InvariantViolation("FILL_ORDER_MISMATCH", f"fill {f.fill_id} belongs to {f.order_id}, stored on {o.order_id}"))
            if f.fill_id in seen_fills:
                v.append(InvariantViolation("DUPLICATE_FILL", f"fill {f.fill_id} appears more than once"))
            seen_fills.add(f.fill_id)
    entry_orders = {o.candidate_id: o for o in orders.values() if o.direction in ("buy", "sell") and o.fills}
    for p in engine.position_registry.open_positions():
        o = entry_orders.get(p.entry_candidate_id)
        if o is None:
            v.append(InvariantViolation("POSITION_WITHOUT_FILL", f"position {p.position_id} ({p.ticker}) has no filled entry order for candidate {p.entry_candidate_id}"))
            continue
        filled = sum(f.quantity for f in o.fills)
        if abs(filled - p.original_quantity) > 1e-6:
            v.append(InvariantViolation("POSITION_FILL_QUANTITY", f"{p.ticker}: entry fills {filled} != original quantity {p.original_quantity}"))
        held = engine.ledger.positions.get(p.ticker, 0.0)
        signed = p.quantity if p.direction == "long" else -p.quantity
        if abs(held - signed) > 1e-6:
            v.append(InvariantViolation("LEDGER_POSITION_MISMATCH", f"{p.ticker}: ledger holds {held}, registry says {signed}"))
    for t, q in engine.ledger.positions.items():
        if abs(q) > 1e-9 and not any(p.ticker == t for p in engine.position_registry.open_positions()):
            v.append(InvariantViolation("LOST_POSITION", f"ledger holds {q} of {t} with no registry record"))
    return v


def check_all(engine, state, initial_cash: float, tol: float = TOL) -> list[InvariantViolation]:
    return check_accounting(engine, state, tol) + check_pnl_reconciles_to_equity(state, initial_cash, tol) + check_orders_fills_positions(engine)


# ------------------------------------------------------------------ persisted-store invariants
PROV_COLUMNS = ("prov_session_id", "prov_strategy_version", "prov_model_version", "prov_config_version", "prov_system_version", "prov_period_type")
_KEYS = {"paper_orders.csv": ["order_id", "status"], "paper_fills.csv": ["fill_id"], "trade_ledger.csv": ["candidate_id"],
         "closed_trades.csv": ["position_id", "candidate_id"], "portfolio_states.csv": ["portfolio_id", "timestamp"], "position_snapshots.csv": ["portfolio_id", "timestamp", "ticker"]}


def check_persisted_stores(stores_dir: Path) -> list[InvariantViolation]:
    """Provenance on every row, no duplicate keys, every fill maps to a persisted order, every trade-ledger entry maps to a filled order."""
    v: list[InvariantViolation] = []
    frames: dict[str, pd.DataFrame] = {}
    for name, key in _KEYS.items():
        p = stores_dir / name
        if not p.exists():
            continue
        df = pd.read_csv(p)
        frames[name] = df
        if df.empty:
            continue
        missing = [c for c in PROV_COLUMNS if c not in df.columns]
        if missing:
            v.append(InvariantViolation("PROVENANCE_COLUMNS_MISSING", f"{name} lacks {missing}"))
        else:
            n = int(df[list(PROV_COLUMNS)].isna().any(axis=1).sum())
            if n:
                v.append(InvariantViolation("PROVENANCE_MISSING", f"{name}: {n} row(s) without session/version provenance"))
        dup = int(df.duplicated(subset=key).sum())
        if dup:
            v.append(InvariantViolation("DUPLICATE_ROWS", f"{name}: {dup} duplicate row(s) on key {key}"))
    if "paper_fills.csv" in frames and "paper_orders.csv" in frames:
        unknown = set(frames["paper_fills.csv"]["order_id"]) - set(frames["paper_orders.csv"]["order_id"])
        if unknown:
            v.append(InvariantViolation("FILL_WITHOUT_ORDER", f"{len(unknown)} persisted fill(s) reference an order that was never persisted"))
    if "trade_ledger.csv" in frames and "paper_orders.csv" in frames:
        orders = frames["paper_orders.csv"]
        filled = set(orders.loc[orders["status"] == "FILLED", "candidate_id"])
        unfilled = set(frames["trade_ledger.csv"]["candidate_id"]) - filled
        if unfilled:
            v.append(InvariantViolation("TRADE_WITHOUT_FILLED_ORDER", f"{len(unfilled)} trade-ledger entr(y/ies) without a persisted FILLED order"))
    return v
