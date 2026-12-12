"""Tests for apex.intraday.options_state.OptionsStateTracker."""

import pandas as pd

from apex.intraday.options import OptionQuote
from apex.intraday.options_state import OptionsStateTracker
from apex.intraday.position_state_machine import PositionState

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _quote(symbol="SPY240621C00500000", underlying="SPY") -> OptionQuote:
    return OptionQuote(
        underlying=underlying, option_symbol=symbol, call_put="call", strike=500.0,
        expiration=pd.Timestamp("2024-06-21", tz="UTC"), market_timestamp=NOW, received_timestamp=NOW,
        bid=1.0, ask=1.2, last=1.1, mid=1.1, volume=100, open_interest=500, implied_volatility=0.2,
        delta=None, gamma=None, theta=None, vega=None,  # yfinance never supplies these
    )


def test_track_creates_flat_position():
    tracker = OptionsStateTracker()
    tracker.track("SPY", "SPY240621C00500000")
    state = tracker.get("SPY240621C00500000")
    assert state.position_state == PositionState.FLAT
    assert state.latest_quote is None


def test_update_quote_auto_tracks_new_contract():
    tracker = OptionsStateTracker()
    tracker.update_quote(_quote())
    state = tracker.get("SPY240621C00500000")
    assert state is not None
    assert state.latest_quote.bid == 1.0


def test_greeks_stay_none_never_fabricated():
    tracker = OptionsStateTracker()
    tracker.update_quote(_quote())
    state = tracker.get("SPY240621C00500000")
    assert state.latest_quote.delta is None
    assert state.latest_quote.gamma is None


def test_underlying_signal_change_flags_options_for_reevaluation():
    tracker = OptionsStateTracker()
    tracker.track("SPY", "SPY240621C00500000")
    tracker.track("SPY", "SPY240621P00500000")
    tracker.track("IWM", "IWM240621C00200000")  # unrelated underlying

    affected = tracker.on_underlying_signal_change("SPY", reason="SIGNAL_REVERSED")

    assert {s.option_symbol for s in affected} == {"SPY240621C00500000", "SPY240621P00500000"}
    assert all(s.needs_reevaluation for s in affected)
    assert tracker.get("IWM240621C00200000").needs_reevaluation is False


def test_clear_reevaluation_flag():
    tracker = OptionsStateTracker()
    tracker.track("SPY", "SPY240621C00500000")
    tracker.on_underlying_signal_change("SPY", reason="REGIME_CHANGE")
    assert tracker.get("SPY240621C00500000").needs_reevaluation is True

    tracker.clear_reevaluation_flag("SPY240621C00500000")
    assert tracker.get("SPY240621C00500000").needs_reevaluation is False


def test_positions_for_underlying_empty_when_none_tracked():
    tracker = OptionsStateTracker()
    assert tracker.positions_for_underlying("SPY") == []
