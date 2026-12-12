"""Tests for apex.intraday.reconciliation.reconcile_portfolio."""

import pandas as pd

from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.order import Fill, OrderStatus, PaperOrder
from apex.intraday.position_registry import PositionRegistry
from apex.intraday.reconciliation import reconcile_portfolio

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _filled_order(ticker="SPY", quantity=50.0, direction="buy", reservation_id=None) -> PaperOrder:
    order = PaperOrder(
        order_id="o1", candidate_id="c1", ticker=ticker, asset_class="ETF", strategy_id="APEX-V1",
        direction=direction, quantity=quantity, submitted_timestamp=NOW, expected_price=500.0,
        reservation_id=reservation_id, status=OrderStatus.FILLED,
    )
    order.apply_fill(Fill(fill_id="f1", order_id="o1", quantity=quantity, price=500.0, timestamp=NOW))
    return order


def test_clean_state_reconciles_ok():
    ledger = PaperPortfolioLedger(initial_cash=75_000.0)
    ledger.positions["SPY"] = 50.0
    registry = PositionRegistry()
    order = _filled_order()

    result = reconcile_portfolio(ledger, registry, [order], NOW)
    assert result.ok
    assert result.issues == []


def test_negative_available_cash_flagged():
    ledger = PaperPortfolioLedger(initial_cash=100.0)
    ledger.reserve("SPY", 50.0, NOW)
    ledger.cash = -10.0  # simulate a corrupted ledger directly
    registry = PositionRegistry()

    result = reconcile_portfolio(ledger, registry, [], NOW)
    assert not result.ok
    codes = {i.code for i in result.issues}
    assert "NEGATIVE_AVAILABLE_CASH" in codes


def test_reserved_capital_remaining_after_order_completion():
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    reservation = ledger.reserve("SPY", 25_000.0, NOW)  # never finalized or released
    order = PaperOrder(
        order_id="o1", candidate_id="c1", ticker="SPY", asset_class="ETF", strategy_id="APEX-V1",
        direction="buy", quantity=50.0, submitted_timestamp=NOW, expected_price=500.0,
        reservation_id=reservation.reservation_id, status=OrderStatus.CANCELLED,
    )
    registry = PositionRegistry()

    result = reconcile_portfolio(ledger, registry, [order], NOW)
    assert not result.ok
    assert any(i.code == "RESERVED_CAPITAL_AFTER_COMPLETION" for i in result.issues)


def test_duplicate_fill_detected():
    ledger = PaperPortfolioLedger(initial_cash=75_000.0)
    ledger.positions["SPY"] = 100.0
    registry = PositionRegistry()
    order1 = _filled_order()
    order2 = PaperOrder(
        order_id="o2", candidate_id="c2", ticker="SPY", asset_class="ETF", strategy_id="APEX-V1",
        direction="buy", quantity=50.0, submitted_timestamp=NOW, expected_price=500.0, status=OrderStatus.FILLED,
    )
    order2.apply_fill(Fill(fill_id="f1", order_id="o2", quantity=50.0, price=500.0, timestamp=NOW))  # same fill_id as order1's

    result = reconcile_portfolio(ledger, registry, [order1, order2], NOW)
    assert not result.ok
    assert any(i.code == "DUPLICATE_FILL" for i in result.issues)


def test_filled_order_without_fills_detected():
    ledger = PaperPortfolioLedger()
    registry = PositionRegistry()
    order = PaperOrder(
        order_id="o1", candidate_id="c1", ticker="SPY", asset_class="ETF", strategy_id="APEX-V1",
        direction="buy", quantity=50.0, submitted_timestamp=NOW, expected_price=500.0, status=OrderStatus.FILLED,
    )
    result = reconcile_portfolio(ledger, registry, [order], NOW)
    assert not result.ok
    assert any(i.code == "FILLED_ORDER_WITHOUT_FILLS" for i in result.issues)


def test_position_without_fill_detected():
    ledger = PaperPortfolioLedger()
    ledger.positions["SPY"] = 50.0  # position exists with no order history at all
    registry = PositionRegistry()

    result = reconcile_portfolio(ledger, registry, [], NOW)
    assert not result.ok
    assert any(i.code == "POSITION_WITHOUT_FILL" for i in result.issues)


def test_quantity_mismatch_between_ledger_and_order_history():
    ledger = PaperPortfolioLedger(initial_cash=75_000.0)
    ledger.positions["SPY"] = 999.0  # doesn't match the filled order's 50 shares
    registry = PositionRegistry()
    order = _filled_order()

    result = reconcile_portfolio(ledger, registry, [order], NOW)
    assert not result.ok
    assert any(i.code == "QUANTITY_MISMATCH" for i in result.issues)


def test_position_registry_mismatch_detected():
    ledger = PaperPortfolioLedger(initial_cash=75_000.0)
    ledger.positions["SPY"] = 30.0
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="ETF", direction="long", quantity=50.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime="Bull / Low Vol", entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="c1", cost_basis=25_000.0,
    )

    result = reconcile_portfolio(ledger, registry, [], NOW)
    assert not result.ok
    assert any(i.code == "POSITION_REGISTRY_MISMATCH" for i in result.issues)


def test_options_position_missing_multiplier_detected():
    ledger = PaperPortfolioLedger(initial_cash=75_000.0)
    ledger.positions["SPY"] = 10.0
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="OPTION", direction="long", quantity=10.0, contract_multiplier=1.0,  # wrong -- should be 100
        entry_price=1.00, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime="Bull / Low Vol", entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="c1", cost_basis=1_000.0, option_symbol="SPY240621C00500000",
    )

    result = reconcile_portfolio(ledger, registry, [], NOW)
    assert not result.ok
    assert any(i.code == "OPTIONS_MULTIPLIER_MISSING" for i in result.issues)
