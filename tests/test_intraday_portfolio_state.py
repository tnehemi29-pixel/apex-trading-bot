"""Tests for apex.intraday.portfolio_state.PortfolioStateTracker."""

import pandas as pd
import pytest

from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.portfolio_state import PortfolioStateTracker, RiskState, TradingState
from apex.intraday.position_registry import PositionRegistry

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def test_flat_portfolio_equity_equals_cash():
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    registry = PositionRegistry()
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.0)

    state = tracker.build(ledger, registry, {}, NOW)
    assert state.equity == 100_000.0
    assert state.cash == 100_000.0
    assert state.available_cash == 100_000.0
    assert state.gross_exposure == 0.0
    assert state.open_position_count == 0


def test_long_position_marked_to_market():
    ledger = PaperPortfolioLedger(initial_cash=75_000.0)
    ledger.positions["SPY"] = 50.0
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="ETF", direction="long", quantity=50.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime="Bull / Low Vol", entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="c1", cost_basis=25_000.0,
    )
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.0)

    state = tracker.build(ledger, registry, {"SPY": 510.0}, NOW)
    # equity = cash(75000) + long market value (50*510=25500)
    assert state.equity == pytest.approx(100_500.0)
    assert state.long_exposure == pytest.approx(25_500.0)
    assert state.gross_exposure == pytest.approx(25_500.0)
    assert state.net_exposure == pytest.approx(25_500.0)
    assert state.unrealized_pnl == pytest.approx(500.0)
    assert state.open_position_count == 1
    assert state.etf_exposure == pytest.approx(25_500.0)
    assert state.options_exposure == 0.0


def test_short_position_is_a_liability_not_an_asset():
    ledger = PaperPortfolioLedger(initial_cash=125_000.0)
    ledger.positions["SPY"] = -50.0
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="ETF", direction="short", quantity=50.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=-0.5, entry_confidence=0.5,
        entry_regime="Bull / Low Vol", entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="c1", cost_basis=25_000.0,
    )
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.0)

    state = tracker.build(ledger, registry, {"SPY": 500.0}, NOW)
    # equity = cash(125000) - short market value(25000) = 100000 (unchanged from initial, price flat)
    assert state.equity == pytest.approx(100_000.0)
    assert state.short_exposure == pytest.approx(25_000.0)
    assert state.net_exposure == pytest.approx(-25_000.0)
    assert state.gross_exposure == pytest.approx(25_000.0)


def test_options_exposure_tracked_separately_from_etf():
    ledger = PaperPortfolioLedger(initial_cash=98_000.0)
    ledger.positions["SPY"] = 10.0
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="OPTION", direction="long", quantity=10.0, contract_multiplier=100.0,
        entry_price=1.00, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime="Bull / Low Vol", entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="c1", cost_basis=1_000.0, option_symbol="SPY240621C00500000",
    )
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.0)

    state = tracker.build(ledger, registry, {"SPY": 1.10}, NOW)
    assert state.options_exposure == pytest.approx(1_100.0)  # 10 * 100 * 1.10
    assert state.etf_exposure == 0.0


def test_drawdown_tracks_peak_equity_across_calls():
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    registry = PositionRegistry()
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.0)

    ledger.cash = 110_000.0
    state1 = tracker.build(ledger, registry, {}, NOW)
    assert state1.peak_equity == pytest.approx(110_000.0)
    assert state1.drawdown == 0.0

    ledger.cash = 99_000.0
    state2 = tracker.build(ledger, registry, {}, NOW)
    assert state2.peak_equity == pytest.approx(110_000.0)  # peak persists
    assert state2.drawdown == pytest.approx((99_000.0 - 110_000.0) / 110_000.0)


def test_daily_pnl_resets_on_start_new_day():
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    registry = PositionRegistry()
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.0)

    ledger.cash = 101_000.0
    state = tracker.build(ledger, registry, {}, NOW)
    assert state.daily_pnl == pytest.approx(1_000.0)

    tracker.start_new_day(101_000.0)
    state2 = tracker.build(ledger, registry, {}, NOW)
    assert state2.daily_pnl == pytest.approx(0.0)


def test_risk_and_trading_state_pass_through():
    ledger = PaperPortfolioLedger()
    registry = PositionRegistry()
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.0)

    state = tracker.build(ledger, registry, {}, NOW, risk_state=RiskState.HALTED, trading_state=TradingState.HALTED)
    assert state.risk_state == RiskState.HALTED
    assert state.trading_state == TradingState.HALTED


def test_money_fields_rounded_to_cents():
    ledger = PaperPortfolioLedger(initial_cash=100_000.333333)
    registry = PositionRegistry()
    tracker = PortfolioStateTracker("p1", initial_cash=100_000.333333)

    state = tracker.build(ledger, registry, {}, NOW)
    assert state.cash == 100_000.33
