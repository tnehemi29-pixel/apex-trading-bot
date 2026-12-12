"""Tests for apex.intraday.order."""

import pandas as pd
import pytest

from apex.intraday.order import (
    Fill, InvalidOrderTransitionError, OrderStatus, PaperOrder, is_terminal_order_status,
    is_valid_order_transition, transition_order,
)

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _order(quantity=100.0) -> PaperOrder:
    return PaperOrder(
        order_id="o1", candidate_id="c1", ticker="SPY", asset_class="ETF", strategy_id="APEX-V1",
        direction="buy", quantity=quantity, submitted_timestamp=NOW, expected_price=500.0,
    )


def test_full_lifecycle_to_filled():
    order = _order()
    for status in [OrderStatus.VALIDATING, OrderStatus.APPROVED, OrderStatus.SUBMITTED, OrderStatus.PENDING_FILL, OrderStatus.FILLED]:
        transition_order(order, status)
    assert order.status == OrderStatus.FILLED


def test_created_cannot_jump_to_filled():
    order = _order()
    assert not is_valid_order_transition(OrderStatus.CREATED, OrderStatus.FILLED)
    with pytest.raises(InvalidOrderTransitionError):
        transition_order(order, OrderStatus.FILLED)


def test_filled_is_terminal():
    order = _order()
    for status in [OrderStatus.VALIDATING, OrderStatus.APPROVED, OrderStatus.SUBMITTED, OrderStatus.PENDING_FILL, OrderStatus.FILLED]:
        transition_order(order, status)
    assert is_terminal_order_status(order.status)
    with pytest.raises(InvalidOrderTransitionError):
        transition_order(order, OrderStatus.CANCELLED)


def test_error_reachable_from_any_non_terminal_state_but_itself_terminal():
    for status in [OrderStatus.CREATED, OrderStatus.VALIDATING, OrderStatus.APPROVED, OrderStatus.SUBMITTED, OrderStatus.PENDING_FILL]:
        order = _order()
        order.status = status
        transition_order(order, OrderStatus.ERROR)
        assert order.status == OrderStatus.ERROR
    assert is_terminal_order_status(OrderStatus.ERROR)


def test_partial_fill_updates_remaining_and_weighted_average_price():
    order = _order(quantity=100.0)
    order.apply_fill(Fill(fill_id="f1", order_id="o1", quantity=60.0, price=500.0, timestamp=NOW))
    assert order.remaining_quantity == 40.0
    assert order.execution_price == 500.0

    order.apply_fill(Fill(fill_id="f2", order_id="o1", quantity=40.0, price=502.0, timestamp=NOW))
    assert order.remaining_quantity == 0.0
    # weighted average: (500*60 + 502*40) / 100 = 500.8
    assert order.execution_price == pytest.approx(500.8)


def test_apply_fill_preserves_total_order_identity():
    order = _order(quantity=100.0)
    order.apply_fill(Fill(fill_id="f1", order_id="o1", quantity=30.0, price=500.0, timestamp=NOW))
    order.apply_fill(Fill(fill_id="f2", order_id="o1", quantity=70.0, price=500.0, timestamp=NOW))
    assert len(order.fills) == 2
    assert order.quantity == 100.0  # original requested quantity never changes
    assert order.remaining_quantity == 0.0
