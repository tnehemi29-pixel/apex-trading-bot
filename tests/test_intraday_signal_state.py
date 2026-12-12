"""Tests for apex.intraday.signal_state.SignalStateEngine -- the core of
Phase 3. Each test is named after the scenario it covers from the
originating request's section 27 test list.
"""

import pandas as pd
import pytest

from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_events import SignalEventType
from apex.intraday.signal_state import (
    EntryContext, EvaluationStatus, SignalKind, SignalObservation, SignalState, SignalStateConfig, SignalStateEngine,
)

TICKER = "SPY"
QUALIFYING_REGIME = "Bull / Low Vol"
NON_QUALIFYING_REGIME = "Bear / High Vol"
BASE_TS = pd.Timestamp("2024-06-10 09:35:00", tz="UTC")


def _obs(
    signal=0.02, confidence=0.5, regime=QUALIFYING_REGIME, minute_offset=0,
    forecast_vol=0.10, ticker=TICKER, market_lag_seconds=1, model_version="m1", strategy_version="APEX-V1",
) -> SignalObservation:
    eval_ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    return SignalObservation(
        ticker=ticker, market_timestamp=eval_ts - pd.Timedelta(seconds=market_lag_seconds),
        evaluation_timestamp=eval_ts, signal=signal, confidence=confidence, forecast_vol=forecast_vol,
        regime=regime, model_version=model_version, strategy_version=strategy_version,
    )


def _event_types(result):
    return {e.event_type for e in result.events}


# -- Signal initialization ---------------------------------------------

def test_first_observation_is_signal_initialized():
    engine = SignalStateEngine()
    result = engine.process(_obs())
    assert SignalEventType.SIGNAL_INITIALIZED in _event_types(result)
    assert result.state.previous_signal is None
    assert result.state.signal_version == 1


# -- Signal change classification ---------------------------------------

def test_signal_unchanged_below_threshold():
    engine = SignalStateEngine()
    engine.process(_obs(signal=0.61, regime=NON_QUALIFYING_REGIME, minute_offset=0))
    result = engine.process(_obs(signal=0.62, regime=NON_QUALIFYING_REGIME, minute_offset=5))
    assert SignalEventType.SIGNAL_UNCHANGED in _event_types(result)


def test_signal_strengthened():
    engine = SignalStateEngine()
    engine.process(_obs(signal=0.61, regime=NON_QUALIFYING_REGIME, minute_offset=0))
    result = engine.process(_obs(signal=0.81, regime=NON_QUALIFYING_REGIME, minute_offset=5))
    assert SignalEventType.SIGNAL_STRENGTHENED in _event_types(result)


def test_signal_weakened():
    engine = SignalStateEngine()
    engine.process(_obs(signal=0.61, regime=NON_QUALIFYING_REGIME, minute_offset=0))
    result = engine.process(_obs(signal=0.18, regime=NON_QUALIFYING_REGIME, minute_offset=5))
    assert SignalEventType.SIGNAL_WEAKENED in _event_types(result)


def test_signal_reversed():
    engine = SignalStateEngine()
    engine.process(_obs(signal=0.20, regime=NON_QUALIFYING_REGIME, minute_offset=0))
    result = engine.process(_obs(signal=-0.20, regime=NON_QUALIFYING_REGIME, minute_offset=5))
    assert SignalEventType.SIGNAL_REVERSED in _event_types(result)


# -- Confidence changes ---------------------------------------------------

def test_confidence_increased():
    engine = SignalStateEngine()
    engine.process(_obs(confidence=0.3, regime=NON_QUALIFYING_REGIME, minute_offset=0))
    result = engine.process(_obs(confidence=0.6, regime=NON_QUALIFYING_REGIME, minute_offset=5))
    assert SignalEventType.CONFIDENCE_INCREASED in _event_types(result)


def test_confidence_decreased():
    engine = SignalStateEngine()
    engine.process(_obs(confidence=0.6, regime=NON_QUALIFYING_REGIME, minute_offset=0))
    result = engine.process(_obs(confidence=0.3, regime=NON_QUALIFYING_REGIME, minute_offset=5))
    assert SignalEventType.CONFIDENCE_DECREASED in _event_types(result)


# -- Regime changes ---------------------------------------------------------

def test_regime_changed_event():
    engine = SignalStateEngine()
    engine.process(_obs(regime="Bull / Low Vol", minute_offset=0))
    result = engine.process(_obs(regime="Bear / Low Vol", minute_offset=5))
    assert SignalEventType.REGIME_CHANGED in _event_types(result)
    assert result.state.regime_changed


# -- Duplicate updates / duplicate events (idempotency) --------------------

def test_duplicate_observation_is_a_noop():
    engine = SignalStateEngine()
    first = engine.process(_obs(minute_offset=0))
    duplicate_obs = _obs(minute_offset=0)  # identical in every respect, same fingerprint bucket
    second = engine.process(duplicate_obs)

    assert second.duplicate is True
    assert second.events == []
    assert second.state.signal_version == first.state.signal_version  # no new version was created


def test_same_market_update_processed_twice_does_not_duplicate_entry_candidate():
    engine = SignalStateEngine(config=SignalStateConfig(debounce_confirmations=1))
    first = engine.process(_obs(minute_offset=0))
    assert SignalEventType.ENTRY_CANDIDATE in _event_types(first)

    # The exact same observation "arrives twice" -- must not produce a
    # second ENTRY_CANDIDATE or advance position state again.
    second = engine.process(_obs(minute_offset=0))
    assert second.duplicate is True
    assert second.state.position_state == PositionState.ENTRY_CANDIDATE


# -- State transitions / debounce -------------------------------------------

def test_debounce_requires_confirmations_before_entry_candidate():
    engine = SignalStateEngine(config=SignalStateConfig(debounce_confirmations=2))
    first = engine.process(_obs(minute_offset=0))
    assert SignalEventType.ENTRY_CANDIDATE not in _event_types(first)
    assert first.state.position_state == PositionState.FLAT

    second = engine.process(_obs(minute_offset=5))
    assert SignalEventType.ENTRY_CANDIDATE in _event_types(second)
    assert second.state.position_state == PositionState.ENTRY_CANDIDATE


def test_debounce_streak_resets_on_non_qualifying_observation():
    engine = SignalStateEngine(config=SignalStateConfig(debounce_confirmations=2))
    engine.process(_obs(minute_offset=0))  # qualifying, streak=1
    engine.process(_obs(regime=NON_QUALIFYING_REGIME, minute_offset=5))  # streak resets to 0
    result = engine.process(_obs(minute_offset=10))  # qualifying again, streak=1 (not 3)

    assert SignalEventType.ENTRY_CANDIDATE not in _event_types(result)


# -- Risk-blocked candidates -------------------------------------------------

def test_risk_blocked_when_portfolio_does_not_allow_entry():
    engine = SignalStateEngine(config=SignalStateConfig(debounce_confirmations=1))
    result = engine.process(_obs(minute_offset=0), entry_context=EntryContext(portfolio_allows_entry=False))

    assert SignalEventType.RISK_BLOCKED in _event_types(result)
    assert SignalEventType.ENTRY_CANDIDATE not in _event_types(result)
    assert result.state.position_state == PositionState.FLAT
    assert result.status == EvaluationStatus.RISK_BLOCKED


# -- Exit candidates (existing open position) --------------------------------

def _seeded_long_engine() -> SignalStateEngine:
    """An engine with SPY already LONG, as if Phase 6 (not built) had
    already advanced it there -- Phase 3 does not itself create open
    positions, so tests exercising exit logic seed the state directly.
    """
    engine = SignalStateEngine()
    seed = SignalState(
        ticker=TICKER, evaluation_timestamp=BASE_TS, data_timestamp=BASE_TS,
        previous_signal=None, current_signal=0.02, signal_change=None,
        previous_confidence=None, current_confidence=0.5, confidence_change=None,
        previous_forecast_vol=None, current_forecast_vol=0.10,
        previous_regime=None, current_regime=QUALIFYING_REGIME, regime_changed=False,
        position_state=PositionState.LONG, last_action="SEEDED", last_action_timestamp=BASE_TS,
        signal_version=1, signal_kind=SignalKind.INTRADAY_SIGNAL, model_version="m1", strategy_version="APEX-V1",
        fingerprint="seed",
    )
    engine.load_state(seed)
    return engine


def test_exit_candidate_when_regime_no_longer_qualifies():
    engine = _seeded_long_engine()
    result = engine.process(_obs(regime=NON_QUALIFYING_REGIME, minute_offset=5))

    assert SignalEventType.EXIT_CANDIDATE in _event_types(result)
    assert result.state.position_state == PositionState.EXIT_CANDIDATE


def test_open_position_holds_when_still_eligible():
    engine = _seeded_long_engine()
    result = engine.process(_obs(regime=QUALIFYING_REGIME, minute_offset=5))

    assert SignalEventType.EXIT_CANDIDATE not in _event_types(result)
    assert result.state.position_state == PositionState.LONG


# -- Stale data ---------------------------------------------------------------

def test_stale_data_blocks_entry_candidate_even_if_otherwise_eligible():
    engine = SignalStateEngine(config=SignalStateConfig(debounce_confirmations=1, max_data_age_seconds=60))
    stale_obs = _obs(minute_offset=0, market_lag_seconds=3600)  # 1 hour old data
    result = engine.process(stale_obs)

    assert SignalEventType.DATA_STALE in _event_types(result)
    assert SignalEventType.ENTRY_CANDIDATE not in _event_types(result)
    assert result.status == EvaluationStatus.DATA_PROBLEM


# -- Look-ahead detection -----------------------------------------------------

def test_lookahead_violation_rejects_evaluation_and_leaves_state_untouched():
    engine = SignalStateEngine()
    eval_ts = BASE_TS
    future_market_ts = BASE_TS + pd.Timedelta(minutes=5)  # after evaluation_timestamp
    bad_obs = SignalObservation(
        ticker=TICKER, market_timestamp=future_market_ts, evaluation_timestamp=eval_ts,
        signal=0.02, confidence=0.5, forecast_vol=0.10, regime=QUALIFYING_REGIME,
        model_version="m1", strategy_version="APEX-V1",
    )
    result = engine.process(bad_obs)

    assert SignalEventType.LOOKAHEAD_VIOLATION in _event_types(result)
    assert result.status == EvaluationStatus.SYSTEM_ERROR
    assert engine.current_state(TICKER) is None  # nothing was recorded


# -- Multi-ticker independence -------------------------------------------------

def test_tickers_are_tracked_independently():
    engine = SignalStateEngine()
    engine.process(_obs(ticker="SPY", signal=0.5, minute_offset=0))
    engine.process(_obs(ticker="IWM", signal=-0.3, minute_offset=0))

    assert engine.current_state("SPY").current_signal == 0.5
    assert engine.current_state("IWM").current_signal == -0.3


# -- Database/cache mismatch (reconciliation) ---------------------------------

def test_reconcile_detects_mismatch():
    engine = SignalStateEngine()
    engine.process(_obs(minute_offset=0))
    persisted_state = engine.current_state(TICKER)

    # Simulate a further in-memory update that was never persisted.
    engine.process(_obs(signal=0.5, minute_offset=5))

    mismatched = engine.reconcile({TICKER: persisted_state})
    assert TICKER in mismatched


def test_reconcile_reports_no_mismatch_when_in_sync():
    engine = SignalStateEngine()
    engine.process(_obs(minute_offset=0))
    current = engine.current_state(TICKER)

    assert engine.reconcile({TICKER: current}) == []
