"""Paper order state machine and data model (Phase 4, spec sections 11,
13-14). Mirrors apex.intraday.position_state_machine's explicit,
enforced-transition-graph pattern -- an order is a completely separate,
local paper simulation, never a real Alpaca (or any other broker) order.
apex.execution.broker.alpaca_paper.AlpacaPaperBroker is untouched by this
module and by everything else in Phase 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import pandas as pd


class OrderStatus(str, Enum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    SUBMITTED = "SUBMITTED"
    PENDING_FILL = "PENDING_FILL"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    ERROR = "ERROR"


_TERMINAL_ORDER_STATUSES = {
    OrderStatus.REJECTED, OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.ERROR,
}

_BASE_ORDER_TRANSITIONS: dict[OrderStatus, set[OrderStatus]] = {
    OrderStatus.CREATED: {OrderStatus.VALIDATING, OrderStatus.REJECTED},
    OrderStatus.VALIDATING: {OrderStatus.APPROVED, OrderStatus.REJECTED},
    OrderStatus.APPROVED: {OrderStatus.SUBMITTED, OrderStatus.CANCELLED},
    OrderStatus.SUBMITTED: {OrderStatus.PENDING_FILL, OrderStatus.CANCELLED},
    OrderStatus.PENDING_FILL: {
        OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED,
    },
    OrderStatus.PARTIALLY_FILLED: {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED},
    OrderStatus.REJECTED: set(),
    OrderStatus.FILLED: set(),
    OrderStatus.CANCELLED: set(),
    OrderStatus.EXPIRED: set(),
    OrderStatus.ERROR: set(),
}

# ERROR is reachable from any non-terminal status (an unrecoverable failure
# during any step of the pipeline) but is itself terminal -- unlike
# apex.intraday.position_state_machine.PositionState.ERROR (which recovers
# to FLAT so a ticker keeps being tracked), an errored order is a closed
# record; a retry creates a brand-new order, never resurrects this one.
ORDER_TRANSITIONS: dict[OrderStatus, set[OrderStatus]] = {
    status: (targets | {OrderStatus.ERROR} if status not in _TERMINAL_ORDER_STATUSES else targets)
    for status, targets in _BASE_ORDER_TRANSITIONS.items()
}


class InvalidOrderTransitionError(ValueError):
    pass


def is_terminal_order_status(status: OrderStatus) -> bool:
    return status in _TERMINAL_ORDER_STATUSES


def is_valid_order_transition(current: OrderStatus, new: OrderStatus) -> bool:
    if current == new:
        return True
    return new in ORDER_TRANSITIONS.get(current, set())


def transition_order(order: "PaperOrder", new_status: OrderStatus) -> None:
    if not is_valid_order_transition(order.status, new_status):
        raise InvalidOrderTransitionError(f"{order.status.value} -> {new_status.value} is not a valid order transition")
    order.status = new_status


@dataclass
class Fill:
    fill_id: str
    order_id: str
    quantity: float
    price: float
    timestamp: pd.Timestamp


@dataclass
class PaperOrder:
    order_id: str
    candidate_id: str
    ticker: str
    asset_class: str  # "ETF" | "OPTION" -- matches apex.execution.base44_payload_mapper's vocabulary
    strategy_id: str
    direction: str  # "buy" | "sell"
    quantity: float
    submitted_timestamp: pd.Timestamp
    expected_price: float
    status: OrderStatus = OrderStatus.CREATED
    remaining_quantity: float = 0.0
    execution_price: float | None = None  # quantity-weighted average across fills, once any fill occurs
    estimated_slippage: float | None = None
    fees: float = 0.0
    fills: list[Fill] = field(default_factory=list)
    reservation_id: str | None = None
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        if self.remaining_quantity == 0.0:
            self.remaining_quantity = self.quantity

    def apply_fill(self, fill: Fill) -> None:
        """Updates remaining quantity and the running quantity-weighted
        average execution price (spec section 14) -- never marks the order
        FILLED itself; the caller decides FILLED vs PARTIALLY_FILLED based
        on whether remaining_quantity reached zero, since that is an order-
        level lifecycle decision, not a Fill's own concern.
        """
        filled_so_far = self.quantity - self.remaining_quantity
        new_total_filled = filled_so_far + fill.quantity
        if self.execution_price is None:
            self.execution_price = fill.price
        else:
            self.execution_price = (
                (self.execution_price * filled_so_far) + (fill.price * fill.quantity)
            ) / new_total_filled
        self.remaining_quantity = round(self.quantity - new_total_filled, 8)
        self.fills.append(fill)
