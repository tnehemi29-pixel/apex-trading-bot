"""Tests for apex.intraday.position_registry.PositionRegistry."""

import pandas as pd
import pytest

from apex.intraday.position_registry import PositionRegistry

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _open_long(registry: PositionRegistry, ticker="SPY", quantity=100.0, entry_price=500.0) -> None:
    registry.open_position(
        ticker=ticker, asset_class="ETF", direction="long", quantity=quantity, contract_multiplier=1.0,
        entry_price=entry_price, entry_timestamp=NOW, entry_market_timestamp=NOW,
        entry_signal=0.02, entry_confidence=0.5, entry_regime="Bull / Low Vol",
        entry_model_version="m1", entry_strategy_version="APEX-V1", entry_candidate_id="cand-1",
        cost_basis=quantity * entry_price,
    )


def test_open_position_is_retrievable():
    registry = PositionRegistry()
    _open_long(registry)
    record = registry.get("SPY")
    assert record.quantity == 100.0
    assert record.original_quantity == 100.0
    assert record.entry_price == 500.0


def test_update_unrealized_long_gain():
    registry = PositionRegistry()
    _open_long(registry, entry_price=500.0)
    unrealized = registry.update_unrealized("SPY", 510.0)
    assert unrealized == pytest.approx(1000.0)  # (510-500)*100


def test_update_unrealized_long_loss():
    registry = PositionRegistry()
    _open_long(registry, entry_price=500.0)
    unrealized = registry.update_unrealized("SPY", 490.0)
    assert unrealized == pytest.approx(-1000.0)


def test_update_unrealized_short_position_inverts_sign():
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="ETF", direction="short", quantity=100.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW,
        entry_signal=-0.02, entry_confidence=0.5, entry_regime="Bull / Low Vol",
        entry_model_version="m1", entry_strategy_version="APEX-V1", entry_candidate_id="cand-1",
        cost_basis=100.0 * 500.0,
    )
    # Price rising against a short is a loss.
    unrealized = registry.update_unrealized("SPY", 510.0)
    assert unrealized == pytest.approx(-1000.0)


def test_peak_and_excursions_track_the_extremes_seen():
    registry = PositionRegistry()
    _open_long(registry, entry_price=500.0)
    registry.update_unrealized("SPY", 510.0)  # +1000
    registry.update_unrealized("SPY", 495.0)  # -500
    registry.update_unrealized("SPY", 505.0)  # +500 (not a new peak)

    record = registry.get("SPY")
    assert record.peak_unrealized_pnl == pytest.approx(1000.0)
    assert record.max_favorable_excursion == pytest.approx(1000.0)
    assert record.max_adverse_excursion == pytest.approx(500.0)


def test_apply_partial_exit_reduces_quantity_and_computes_realized_pnl():
    registry = PositionRegistry()
    _open_long(registry, quantity=100.0, entry_price=500.0)
    realized = registry.apply_partial_exit("SPY", exited_quantity=40.0, exit_price=510.0, fees=5.0)

    # (510-500)*40 - 5 fees = 395
    assert realized == pytest.approx(395.0)
    record = registry.get("SPY")
    assert record.quantity == pytest.approx(60.0)
    assert record.exited_quantity == pytest.approx(40.0)
    assert record.realized_pnl == pytest.approx(395.0)


def test_apply_partial_exit_does_not_remove_from_registry():
    registry = PositionRegistry()
    _open_long(registry, quantity=100.0)
    registry.apply_partial_exit("SPY", 100.0, 510.0, 5.0)  # fully exited by quantity
    assert registry.get("SPY") is not None  # still present until close() is called explicitly


def test_close_removes_position():
    registry = PositionRegistry()
    _open_long(registry)
    registry.apply_partial_exit("SPY", 100.0, 510.0, 5.0)
    closed = registry.close("SPY")
    assert closed is not None
    assert registry.get("SPY") is None


def test_short_position_realized_pnl_sign():
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="ETF", direction="short", quantity=100.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW,
        entry_signal=-0.02, entry_confidence=0.5, entry_regime="Bull / Low Vol",
        entry_model_version="m1", entry_strategy_version="APEX-V1", entry_candidate_id="cand-1",
        cost_basis=100.0 * 500.0,
    )
    # Buying back a short at a lower price than entry is a gain.
    realized = registry.apply_partial_exit("SPY", 100.0, 480.0, 5.0)
    assert realized == pytest.approx((500.0 - 480.0) * 100.0 - 5.0)


def test_option_contract_multiplier_applied_to_unrealized_and_realized():
    registry = PositionRegistry()
    registry.open_position(
        ticker="SPY", asset_class="OPTION", direction="long", quantity=10.0, contract_multiplier=100.0,
        entry_price=1.00, entry_timestamp=NOW, entry_market_timestamp=NOW,
        entry_signal=0.02, entry_confidence=0.5, entry_regime="Bull / Low Vol",
        entry_model_version="m1", entry_strategy_version="APEX-V1", entry_candidate_id="cand-1",
        cost_basis=10.0 * 100.0 * 1.00, option_symbol="SPY240621C00500000",
    )
    unrealized = registry.update_unrealized("SPY", 1.10)
    assert unrealized == pytest.approx((1.10 - 1.00) * 10.0 * 100.0)  # not the underlying's price

    realized = registry.apply_partial_exit("SPY", 10.0, 1.10, 2.0)
    assert realized == pytest.approx((1.10 - 1.00) * 10.0 * 100.0 - 2.0)
