"""Tests for apex.intraday.position_risk.build_position_risk."""

import pandas as pd
import pytest

from apex.intraday.options import OptionQuote
from apex.intraday.position_registry import PositionRegistry
from apex.intraday.position_risk import LiquidityStatus, PositionRiskStatus, build_position_risk

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _etf_record(entry_price=500.0, quantity=50.0, entry_timestamp=NOW):
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="ETF", direction="long", quantity=quantity, contract_multiplier=1.0,
        entry_price=entry_price, entry_timestamp=entry_timestamp, entry_market_timestamp=entry_timestamp,
        entry_signal=0.5, entry_confidence=0.5, entry_regime="Bull / Low Vol", entry_model_version="m1",
        entry_strategy_version="APEX-V1", entry_candidate_id="c1", cost_basis=quantity * entry_price,
    )
    return registry.get("SPY")


def test_etf_position_risk_basic_fields():
    record = _etf_record()
    risk = build_position_risk(record, current_price=510.0, now=NOW, portfolio_equity=100_000.0)

    assert risk.symbol == "SPY"
    assert risk.market_value == pytest.approx(25_500.0)
    assert risk.unrealized_pnl == pytest.approx(500.0)
    assert risk.unrealized_pnl_pct == pytest.approx(500.0 / 25_000.0)
    assert risk.portfolio_weight == pytest.approx(25_500.0 / 100_000.0)
    assert risk.underlying is None
    assert risk.delta is None


def test_days_held_computed_from_entry_timestamp():
    record = _etf_record(entry_timestamp=NOW - pd.Timedelta(days=3))
    risk = build_position_risk(record, current_price=500.0, now=NOW)
    assert risk.days_held == pytest.approx(3.0, abs=0.01)


def test_missing_current_price_falls_back_to_entry_price_and_marks_status_unknown():
    record = _etf_record(entry_price=500.0)
    risk = build_position_risk(record, current_price=None, now=NOW)
    assert risk.current_price == 500.0
    assert risk.unrealized_pnl == 0.0
    assert risk.risk_status == PositionRiskStatus.UNKNOWN


def test_large_loss_marks_elevated_risk_status():
    record = _etf_record(entry_price=500.0)
    risk = build_position_risk(record, current_price=440.0, now=NOW)  # -12% move
    assert risk.risk_status == PositionRiskStatus.ELEVATED


def _option_record():
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="OPTION", direction="long", quantity=10.0, contract_multiplier=100.0,
        entry_price=1.00, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime="Bull / Low Vol", entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="c1", cost_basis=1_000.0, option_symbol="SPY240621C00500000",
    )
    return registry.get("SPY")


def _option_quote(bid=1.00, ask=1.02, open_interest=500, expiration_days=30):
    return OptionQuote(
        underlying="SPY", option_symbol="SPY240621C00500000", call_put="call", strike=500.0,
        expiration=NOW + pd.Timedelta(days=expiration_days), market_timestamp=NOW, received_timestamp=NOW,
        bid=bid, ask=ask, last=(bid + ask) / 2, mid=(bid + ask) / 2, volume=100, open_interest=open_interest,
        implied_volatility=0.2, delta=None, gamma=None, theta=None, vega=None,
    )


def test_option_position_risk_includes_options_fields():
    record = _option_record()
    quote = _option_quote()
    risk = build_position_risk(record, current_price=1.10, now=NOW, option_quote=quote)

    assert risk.underlying == "SPY"
    assert risk.contract_id == "SPY240621C00500000"
    assert risk.option_type == "call"
    assert risk.strike == 500.0
    assert risk.market_value == pytest.approx(10 * 100 * 1.10)
    assert risk.days_to_expiration == pytest.approx(30.0, abs=0.01)


def test_option_greeks_stay_none_when_provider_does_not_supply_them():
    record = _option_record()
    quote = _option_quote()
    risk = build_position_risk(record, current_price=1.10, now=NOW, option_quote=quote)
    assert risk.delta is None
    assert risk.gamma is None
    assert risk.theta is None
    assert risk.vega is None


def test_wide_option_spread_marks_thin_liquidity_and_elevated_risk():
    record = _option_record()
    wide_quote = _option_quote(bid=1.00, ask=1.30)  # 30% spread
    risk = build_position_risk(record, current_price=1.10, now=NOW, option_quote=wide_quote)
    assert risk.liquidity_status == LiquidityStatus.THIN
    assert risk.risk_status == PositionRiskStatus.ELEVATED


def test_near_expiration_marks_elevated_risk():
    record = _option_record()
    near_expiry_quote = _option_quote(expiration_days=0.5)
    risk = build_position_risk(record, current_price=1.10, now=NOW, option_quote=near_expiry_quote)
    assert risk.risk_status == PositionRiskStatus.ELEVATED


def test_no_option_quote_means_unknown_liquidity_not_fabricated():
    record = _option_record()
    risk = build_position_risk(record, current_price=1.10, now=NOW, option_quote=None)
    assert risk.liquidity_status == LiquidityStatus.UNKNOWN
    assert risk.spread_pct is None


def test_contract_multiplier_applied_to_etf_position_too_as_neutral_one():
    record = _etf_record()
    risk = build_position_risk(record, current_price=500.0, now=NOW)
    assert risk.contract_multiplier == 1.0
