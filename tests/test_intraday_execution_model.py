"""Tests for apex.intraday.execution_model."""

import pandas as pd
import pytest

from apex.intraday.execution_model import (
    APEX_V1_FEE_BPS, ExecutionAssumption, ExecutionConfig, ExecutionError, simulate_fill,
)

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def test_fee_bps_matches_v1_production_cost():
    # scripts/prospective_daily_job.py's COST_BPS = 5.0 -- reused, not invented.
    assert APEX_V1_FEE_BPS == 5.0


def test_aggressor_buy_fills_at_ask():
    fill = simulate_fill("buy", 100, NOW, bid=99.9, ask=100.1, last=100.0)
    assert fill.execution_price == pytest.approx(100.1)
    assert fill.expected_price == pytest.approx(100.0)  # midpoint


def test_aggressor_sell_fills_at_bid():
    fill = simulate_fill("sell", 100, NOW, bid=99.9, ask=100.1, last=100.0)
    assert fill.execution_price == pytest.approx(99.9)


def test_midpoint_assumption_fills_at_mid():
    config = ExecutionConfig(assumption=ExecutionAssumption.MIDPOINT)
    fill = simulate_fill("buy", 100, NOW, bid=99.9, ask=100.1, last=100.0, config=config)
    assert fill.execution_price == pytest.approx(100.0)


def test_additional_slippage_moves_price_against_the_trader():
    config = ExecutionConfig(additional_slippage_bps=10.0)  # 0.1%
    buy_fill = simulate_fill("buy", 100, NOW, bid=99.9, ask=100.1, last=100.0, config=config)
    sell_fill = simulate_fill("sell", 100, NOW, bid=99.9, ask=100.1, last=100.0, config=config)
    assert buy_fill.execution_price > 100.1  # buy gets worse (higher)
    assert sell_fill.execution_price < 99.9  # sell gets worse (lower)


def test_fees_computed_on_notional():
    fill = simulate_fill("buy", 100, NOW, bid=99.9, ask=100.1, last=100.0)
    expected_fees = 100.1 * 100 * (APEX_V1_FEE_BPS / 10_000)
    assert fill.fees == pytest.approx(expected_fees)


def test_falls_back_to_last_when_no_bid_ask():
    fill = simulate_fill("buy", 100, NOW, bid=None, ask=None, last=100.0)
    assert fill.execution_price == pytest.approx(100.0)
    assert fill.spread is None


def test_raises_when_no_price_information_at_all():
    with pytest.raises(ExecutionError):
        simulate_fill("buy", 100, NOW, bid=None, ask=None, last=None)


def test_invalid_direction_raises():
    with pytest.raises(ValueError):
        simulate_fill("hold", 100, NOW, bid=99.9, ask=100.1, last=100.0)


def test_slippage_reported_is_gross_dollar_amount():
    fill = simulate_fill("buy", 100, NOW, bid=99.9, ask=100.1, last=100.0)
    # execution_price(100.1) - expected_price(100.0) = 0.1, * 100 shares
    assert fill.slippage == pytest.approx(10.0)
