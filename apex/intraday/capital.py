"""Simulated paper-portfolio capital ledger (Phase 4, spec sections 19,
27, 29). Entirely separate from APEX-V1's real Alpaca paper account and
its CSV ledger (apex.execution.prospective_ledger) -- see
apex.intraday.execution_model's module docstring for why.

Capital reservation (section 19) prevents two candidates from both
assuming the same cash is available: `reserve()` is a single, atomic
method call that checks available cash and commits the reservation in one
step, with no gap between "check" and "commit" a second caller could land
in. Section 27's race-condition example ("Candidate A sees $10,000 cash,
Candidate B sees $10,000 cash, both spend $8,000") cannot occur here as
long as callers always go through `reserve()` rather than reading
`.cash` and deciding independently -- **this codebase has no threads or
async code anywhere** (confirmed when Phase 2 was built), so every call
into this ledger today is already sequential; this design is what would
also make it safe under real concurrency later, but a real lock/mutex is
not added since nothing here currently runs concurrently to be protected
against.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from apex.intraday.ids import new_id


class ReservationStatus(str, Enum):
    ACTIVE = "ACTIVE"
    RELEASED = "RELEASED"
    FINALIZED = "FINALIZED"


@dataclass
class CapitalReservation:
    reservation_id: str
    ticker: str
    amount: float
    created_at: pd.Timestamp
    status: ReservationStatus = ReservationStatus.ACTIVE


@dataclass
class QuantityReservation:
    """Phase 5's exit-side analog of CapitalReservation: instead of
    reserving cash against a new entry, this reserves *quantity* out of an
    existing position against a pending exit -- the mechanism spec section
    23 requires so two simultaneous exit candidates for the same 100-share
    position cannot both claim the full 100 shares.
    """
    reservation_id: str
    ticker: str
    quantity: float
    created_at: pd.Timestamp
    status: ReservationStatus = ReservationStatus.ACTIVE


class InsufficientCapitalError(RuntimeError):
    pass


class PaperPortfolioLedger:
    def __init__(self, initial_cash: float = 100_000.0) -> None:
        self.cash = initial_cash
        self.positions: dict[str, float] = {}
        self._reservations: dict[str, CapitalReservation] = {}
        self._quantity_reservations: dict[str, QuantityReservation] = {}

    def total_reserved_cash(self) -> float:
        """Added for Phase 6 (apex.intraday.portfolio_state): the
        `reserved_cash` component of PortfolioState -- exposed as a public
        method rather than making callers reach into `_reservations`.
        """
        return sum(r.amount for r in self._reservations.values() if r.status == ReservationStatus.ACTIVE)

    def available_cash(self) -> float:
        return self.cash - self.total_reserved_cash()

    def position_qty(self, ticker: str) -> float:
        return self.positions.get(ticker, 0.0)

    def open_position_count(self) -> int:
        return sum(1 for qty in self.positions.values() if qty != 0)

    def equity(self, mark_prices: dict[str, float]) -> float:
        market_value = sum(qty * mark_prices.get(ticker, 0.0) for ticker, qty in self.positions.items())
        return self.cash + market_value

    def reserve(self, ticker: str, amount: float, timestamp: pd.Timestamp) -> CapitalReservation | None:
        """Atomically checks available cash and, if sufficient, commits a
        reservation in the same call -- returns None (not an exception) on
        insufficient capital, since "not enough cash" is an expected,
        common rejection outcome (ENTRY_REJECTED with INSUFFICIENT_CAPITAL),
        not a programming error.
        """
        if amount < 0:
            raise ValueError("reservation amount must be non-negative")
        if amount > self.available_cash():
            return None
        reservation = CapitalReservation(
            reservation_id=new_id("reservation"), ticker=ticker, amount=amount, created_at=timestamp,
        )
        self._reservations[reservation.reservation_id] = reservation
        return reservation

    def release(self, reservation_id: str) -> bool:
        """Releases a reservation without applying it -- used when an
        order is cancelled or rejected after capital was reserved but
        before any fill occurred.
        """
        reservation = self._reservations.get(reservation_id)
        if reservation is None or reservation.status != ReservationStatus.ACTIVE:
            return False
        reservation.status = ReservationStatus.RELEASED
        return True

    def finalize_fill(self, reservation_id: str, ticker: str, direction: str, quantity: float, actual_cost: float) -> bool:
        """Applies a real (simulated) fill: adjusts cash by the actual
        executed cost (which may differ from the reserved estimate --
        e.g. a partial fill, or slippage moving the price) and updates the
        position. Marks the reservation FINALIZED so it stops counting
        against `available_cash()` (its purpose -- holding cash aside
        until the fill outcome is known -- is now complete).
        """
        reservation = self._reservations.get(reservation_id)
        if reservation is None or reservation.status != ReservationStatus.ACTIVE:
            return False
        if direction not in ("buy", "sell"):
            raise ValueError(f"direction must be 'buy' or 'sell', got {direction!r}")

        signed_qty = quantity if direction == "buy" else -quantity
        self.positions[ticker] = self.positions.get(ticker, 0.0) + signed_qty
        self.cash += -actual_cost if direction == "buy" else actual_cost
        reservation.status = ReservationStatus.FINALIZED
        return True

    def get_reservation(self, reservation_id: str) -> CapitalReservation | None:
        return self._reservations.get(reservation_id)

    def reserved_quantity(self, ticker: str) -> float:
        return sum(
            r.quantity for r in self._quantity_reservations.values()
            if r.status == ReservationStatus.ACTIVE and r.ticker == ticker
        )

    def available_quantity(self, ticker: str) -> float:
        """The portion of an open position not already claimed by another
        pending exit (spec section 23). Uses the position's absolute size
        so this works the same way for a LONG (positive qty) or SHORT
        (negative qty) position.
        """
        return abs(self.position_qty(ticker)) - self.reserved_quantity(ticker)

    def reserve_quantity(self, ticker: str, quantity: float, timestamp: pd.Timestamp) -> QuantityReservation | None:
        """Atomically checks available (unreserved) quantity and, if
        sufficient, commits a reservation in the same call -- same
        atomicity guarantee as `reserve()`, applied to position quantity
        instead of cash.
        """
        if quantity < 0:
            raise ValueError("reservation quantity must be non-negative")
        if quantity > self.available_quantity(ticker):
            return None
        reservation = QuantityReservation(
            reservation_id=new_id("qty_reservation"), ticker=ticker, quantity=quantity, created_at=timestamp,
        )
        self._quantity_reservations[reservation.reservation_id] = reservation
        return reservation

    def release_quantity(self, reservation_id: str) -> bool:
        reservation = self._quantity_reservations.get(reservation_id)
        if reservation is None or reservation.status != ReservationStatus.ACTIVE:
            return False
        reservation.status = ReservationStatus.RELEASED
        return True

    def finalize_exit(self, reservation_id: str, ticker: str, quantity: float, proceeds: float) -> bool:
        """Applies a confirmed exit fill: reduces the open position by
        `quantity` (toward zero -- works for both a LONG being sold down
        and a SHORT being bought back down) and credits `proceeds` (the
        actual simulated exit value, net of fees; negative for buying back
        a short) to cash. Capital is released only now, on confirmed fill
        (spec section 24) -- never when an exit is merely requested.
        """
        reservation = self._quantity_reservations.get(reservation_id)
        if reservation is None or reservation.status != ReservationStatus.ACTIVE:
            return False
        current_qty = self.positions.get(ticker, 0.0)
        direction_sign = 1 if current_qty > 0 else -1
        self.positions[ticker] = current_qty - direction_sign * quantity
        self.cash += proceeds
        reservation.status = ReservationStatus.FINALIZED
        return True

    def get_quantity_reservation(self, reservation_id: str) -> QuantityReservation | None:
        return self._quantity_reservations.get(reservation_id)
