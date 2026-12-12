"""Tests for apex.intraday.risk_engine.RiskEngine."""

import pandas as pd
import pytest

from apex.intraday.portfolio_state import PortfolioState, RiskState, TradingState
from apex.intraday.position_risk import LiquidityStatus, PositionRisk, PositionRiskStatus
from apex.intraday.risk_engine import ReasonCode, RiskEngine, RiskLimits

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _portfolio_state(equity=100_000.0, available_cash=100_000.0, gross_exposure=0.0, net_exposure=0.0,
                      options_exposure=0.0, daily_pnl=0.0, drawdown=0.0, open_position_count=0) -> PortfolioState:
    return PortfolioState(
        portfolio_id="p1", timestamp=NOW, cash=available_cash, reserved_cash=0.0, available_cash=available_cash,
        gross_exposure=gross_exposure, net_exposure=net_exposure, equity=equity, unrealized_pnl=0.0,
        realized_pnl=0.0, total_pnl=0.0, daily_pnl=daily_pnl, peak_equity=equity, drawdown=drawdown,
        open_position_count=open_position_count, long_exposure=gross_exposure, short_exposure=0.0,
        options_exposure=options_exposure, etf_exposure=gross_exposure - options_exposure,
        risk_state=RiskState.NORMAL, trading_state=TradingState.ACTIVE,
    )


def _position(symbol="XLF", asset_class="ETF", market_value=10_000.0) -> PositionRisk:
    return PositionRisk(
        symbol=symbol, asset_class=asset_class, quantity=20.0, entry_price=500.0, current_price=500.0,
        market_value=market_value, cost_basis=market_value, unrealized_pnl=0.0, unrealized_pnl_pct=0.0,
        realized_pnl=0.0, portfolio_weight=0.1, direction="long", days_held=1.0,
        liquidity_status=LiquidityStatus.OK, risk_status=PositionRiskStatus.NORMAL,
    )


# -- Basic approval -------------------------------------------------------

def test_valid_entry_within_all_limits_is_approved():
    engine = RiskEngine()
    decision = engine.evaluate_entry(
        "SPY", "ETF", "long", 20_000.0, _portfolio_state(), [], data_age_seconds=10,
    )
    assert decision.approved
    assert decision.reason_codes == []


# -- Position limit --------------------------------------------------------

def test_position_limit_blocks_new_ticker_when_at_max():
    limits = RiskLimits(max_positions=2)
    engine = RiskEngine(limits)
    open_positions = [_position("SPY"), _position("IWM")]
    decision = engine.evaluate_entry("XLF", "ETF", "long", 5_000.0, _portfolio_state(open_position_count=2), open_positions, data_age_seconds=10)

    assert not decision.approved
    assert ReasonCode.POSITION_LIMIT_REACHED in decision.reason_codes
    assert "MAX_POSITIONS" in decision.limits_triggered


def test_position_limit_does_not_block_adding_to_already_open_ticker():
    limits = RiskLimits(max_positions=1)
    engine = RiskEngine(limits)
    open_positions = [_position("SPY")]
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), open_positions, data_age_seconds=10)
    assert ReasonCode.POSITION_LIMIT_REACHED not in decision.reason_codes


# -- Exposure limits ---------------------------------------------------------

def test_gross_exposure_limit_blocks_entry():
    limits = RiskLimits(max_gross_exposure_pct=0.5)
    engine = RiskEngine(limits)
    state = _portfolio_state(equity=100_000.0, gross_exposure=40_000.0)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 20_000.0, state, [], data_age_seconds=10)

    assert not decision.approved
    assert ReasonCode.EXPOSURE_LIMIT_REACHED in decision.reason_codes
    assert "MAX_GROSS_EXPOSURE" in decision.limits_triggered
    assert decision.projected_exposure == pytest.approx(60_000.0)


def test_net_exposure_limit_blocks_entry():
    limits = RiskLimits(max_net_exposure_pct=0.3, max_gross_exposure_pct=1.0)
    engine = RiskEngine(limits)
    state = _portfolio_state(equity=100_000.0, gross_exposure=20_000.0, net_exposure=20_000.0)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 20_000.0, state, [], data_age_seconds=10)

    assert not decision.approved
    assert "MAX_NET_EXPOSURE" in decision.limits_triggered


# -- Position size / weight ---------------------------------------------------

def test_max_single_position_value_blocks_oversized_entry():
    limits = RiskLimits(max_single_position_value=10_000.0)
    engine = RiskEngine(limits)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 15_000.0, _portfolio_state(), [], data_age_seconds=10)
    assert not decision.approved
    assert ReasonCode.POSITION_SIZE_LIMIT in decision.reason_codes


def test_position_weight_limit_blocks_entry():
    limits = RiskLimits(max_position_weight_pct=0.1, max_single_position_value=1_000_000.0)
    engine = RiskEngine(limits)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 20_000.0, _portfolio_state(equity=100_000.0), [], data_age_seconds=10)
    assert not decision.approved
    assert "MAX_POSITION_WEIGHT" in decision.limits_triggered


def test_high_concentration_warning_below_hard_block_threshold():
    limits = RiskLimits(max_position_weight_pct=0.25, max_single_position_value=1_000_000.0)
    engine = RiskEngine(limits)
    # 21% of equity -- above the 80%-of-limit warning line (20%) but below the 25% hard block.
    decision = engine.evaluate_entry("SPY", "ETF", "long", 21_000.0, _portfolio_state(equity=100_000.0), [], data_age_seconds=10)
    assert decision.approved
    assert ReasonCode.HIGH_CONCENTRATION in decision.warnings


# -- Options exposure -----------------------------------------------------

def test_options_exposure_limit_blocks_entry():
    limits = RiskLimits(max_options_exposure_pct=0.1)
    engine = RiskEngine(limits)
    state = _portfolio_state(equity=100_000.0, gross_exposure=5_000.0, options_exposure=5_000.0)
    decision = engine.evaluate_entry("SPY", "OPTION", "long", 10_000.0, state, [], data_age_seconds=10)
    assert not decision.approved
    assert ReasonCode.OPTIONS_EXPOSURE_LIMIT in decision.reason_codes


def test_max_concurrent_options_blocks_new_options_entry():
    limits = RiskLimits(max_concurrent_options=1)
    engine = RiskEngine(limits)
    open_positions = [_position("SPY", asset_class="OPTION")]
    decision = engine.evaluate_entry("IWM", "OPTION", "long", 1_000.0, _portfolio_state(), open_positions, data_age_seconds=10)
    assert not decision.approved
    assert "MAX_CONCURRENT_OPTIONS" in decision.limits_triggered


def test_low_open_interest_is_a_warning_not_a_block():
    limits = RiskLimits(min_option_open_interest=50)
    engine = RiskEngine(limits)
    decision = engine.evaluate_entry("SPY", "OPTION", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=10, option_open_interest=5)
    assert decision.approved
    assert ReasonCode.LOW_OPTION_OI in decision.warnings


# -- Cash --------------------------------------------------------------------

def test_insufficient_cash_blocks_entry():
    engine = RiskEngine()
    state = _portfolio_state(available_cash=5_000.0)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 10_000.0, state, [], data_age_seconds=10)
    assert not decision.approved
    assert ReasonCode.INSUFFICIENT_CASH in decision.reason_codes


def test_min_available_cash_floor_blocks_entry_even_with_enough_raw_cash():
    limits = RiskLimits(min_available_cash=95_000.0)
    engine = RiskEngine(limits)
    state = _portfolio_state(available_cash=100_000.0)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 10_000.0, state, [], data_age_seconds=10)
    assert not decision.approved
    assert "MIN_AVAILABLE_CASH" in decision.limits_triggered


# -- Data freshness / pricing / duplicates ------------------------------------

def test_stale_data_blocks_entry():
    limits = RiskLimits(max_data_age_seconds=60)
    engine = RiskEngine(limits)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=3600)
    assert not decision.approved
    assert ReasonCode.DATA_STALE in decision.reason_codes


def test_invalid_pricing_blocks_entry():
    engine = RiskEngine()
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=10, bar_valid=False)
    assert not decision.approved
    assert ReasonCode.INVALID_PRICING in decision.reason_codes


def test_zero_or_negative_notional_is_invalid_pricing():
    engine = RiskEngine()
    decision = engine.evaluate_entry("SPY", "ETF", "long", 0.0, _portfolio_state(), [], data_age_seconds=10)
    assert not decision.approved
    assert ReasonCode.INVALID_PRICING in decision.reason_codes


def test_duplicate_order_blocks_entry():
    engine = RiskEngine()
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=10, is_duplicate=True)
    assert not decision.approved
    assert ReasonCode.DUPLICATE_ORDER in decision.reason_codes


# -- Liquidity -----------------------------------------------------------------

def test_wide_spread_blocks_entry():
    limits = RiskLimits(max_spread_fraction=0.02)
    engine = RiskEngine(limits)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=10, quote_spread_fraction=0.05)
    assert not decision.approved
    assert ReasonCode.LIQUIDITY_FAILURE in decision.reason_codes


def test_moderately_wide_spread_is_a_warning_not_a_block():
    limits = RiskLimits(max_spread_fraction=0.02)
    engine = RiskEngine(limits)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=10, quote_spread_fraction=0.015)
    assert decision.approved
    assert ReasonCode.LARGE_SPREAD in decision.warnings


# -- Risk halt -------------------------------------------------------------

def test_active_halt_blocks_new_entries():
    engine = RiskEngine()
    engine.halt(NOW, "MAX_DAILY_LOSS", trigger_value=0.06, threshold=0.05)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=10)
    assert not decision.approved
    assert ReasonCode.RISK_HALT_ACTIVE in decision.reason_codes


def test_halt_does_not_block_exits():
    engine = RiskEngine()
    engine.halt(NOW, "MAX_DAILY_LOSS", trigger_value=0.06, threshold=0.05)
    decision = engine.evaluate_exit(data_age_seconds=10)
    assert decision.approved  # exits remain available under a halt (spec section 11)


def test_resume_clears_halt():
    engine = RiskEngine()
    engine.halt(NOW, "MAX_DAILY_LOSS")
    assert engine.is_halted
    engine.resume()
    assert not engine.is_halted
    decision = engine.evaluate_entry("SPY", "ETF", "long", 1_000.0, _portfolio_state(), [], data_age_seconds=10)
    assert decision.approved


# -- Halt condition detection ------------------------------------------------

def test_check_halt_conditions_detects_daily_loss_breach():
    limits = RiskLimits(max_daily_loss_pct=0.05)
    engine = RiskEngine(limits)
    state = _portfolio_state(equity=100_000.0, daily_pnl=-6_000.0)
    result = engine.check_halt_conditions(state)
    assert result is not None
    reason, trigger, threshold = result
    assert reason == "MAX_DAILY_LOSS"
    assert trigger == pytest.approx(0.06)


def test_check_halt_conditions_detects_drawdown_breach():
    limits = RiskLimits(max_portfolio_drawdown_pct=0.10, max_daily_loss_pct=1.0)
    engine = RiskEngine(limits)
    state = _portfolio_state(equity=90_000.0, drawdown=-0.12)
    result = engine.check_halt_conditions(state)
    assert result is not None
    assert result[0] == "MAX_PORTFOLIO_DRAWDOWN"


def test_check_halt_conditions_returns_none_when_healthy():
    engine = RiskEngine()
    state = _portfolio_state(equity=100_000.0, daily_pnl=500.0, drawdown=-0.01)
    assert engine.check_halt_conditions(state) is None


def test_check_halt_conditions_respects_disabled_flag():
    limits = RiskLimits(risk_halt_enabled=False, max_daily_loss_pct=0.01)
    engine = RiskEngine(limits)
    state = _portfolio_state(equity=100_000.0, daily_pnl=-50_000.0)
    assert engine.check_halt_conditions(state) is None


# -- Sector exposure (optional, never estimated) ------------------------------

def test_sector_exposure_unenforced_without_sector_map():
    limits = RiskLimits(max_sector_exposure_pct=0.1)
    engine = RiskEngine(limits, sector_map=None)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 50_000.0, _portfolio_state(equity=100_000.0), [], data_age_seconds=10)
    assert ReasonCode.SECTOR_EXPOSURE_LIMIT not in decision.reason_codes


def test_sector_exposure_enforced_when_sector_map_provided():
    limits = RiskLimits(max_sector_exposure_pct=0.2, max_gross_exposure_pct=1.0, max_position_weight_pct=1.0, max_single_position_value=1_000_000.0)
    engine = RiskEngine(limits, sector_map={"SPY": "broad_market", "IWM": "broad_market"})
    open_positions = [_position("IWM", market_value=15_000.0)]
    state = _portfolio_state(equity=100_000.0, gross_exposure=15_000.0)
    decision = engine.evaluate_entry("SPY", "ETF", "long", 10_000.0, state, open_positions, data_age_seconds=10)

    assert not decision.approved
    assert ReasonCode.SECTOR_EXPOSURE_LIMIT in decision.reason_codes


# -- Exit evaluation ------------------------------------------------------------

def test_exit_blocked_on_stale_data():
    limits = RiskLimits(max_data_age_seconds=60)
    engine = RiskEngine(limits)
    decision = engine.evaluate_exit(data_age_seconds=3600)
    assert not decision.approved
    assert ReasonCode.DATA_STALE in decision.reason_codes


def test_exit_blocked_on_invalid_portfolio_state():
    engine = RiskEngine()
    decision = engine.evaluate_exit(data_age_seconds=10, portfolio_state_valid=False)
    assert not decision.approved
    assert ReasonCode.PORTFOLIO_STATE_INVALID in decision.reason_codes


def test_exit_blocked_on_duplicate():
    engine = RiskEngine()
    decision = engine.evaluate_exit(data_age_seconds=10, is_duplicate=True)
    assert not decision.approved
