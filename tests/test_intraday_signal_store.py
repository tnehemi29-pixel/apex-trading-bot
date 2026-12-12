"""Tests for apex.intraday.signal_store -- persistence and the restart-
recovery round trip (spec section 23).
"""

import pandas as pd

from apex.intraday.opportunity import OpportunityEngine, RejectionReason
from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_state import SignalObservation, SignalStateEngine
from apex.intraday.signal_store import (
    append_opportunity_event, append_position_state_change, append_signal_events, append_signal_snapshot,
    latest_snapshot_per_ticker, load_opportunity_events, load_position_state_changes, load_signal_events,
    load_signal_snapshots, load_signal_versions, maybe_record_signal_version,
)

TICKER = "SPY"
BASE_TS = pd.Timestamp("2024-06-10 09:35:00", tz="UTC")


def _obs(signal=0.02, minute_offset=0, model_version="m1", strategy_version="APEX-V1") -> SignalObservation:
    eval_ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    return SignalObservation(
        ticker=TICKER, market_timestamp=eval_ts - pd.Timedelta(seconds=1), evaluation_timestamp=eval_ts,
        signal=signal, confidence=0.5, forecast_vol=0.10, regime="Bull / Low Vol",
        model_version=model_version, strategy_version=strategy_version,
    )


def test_signal_events_round_trip(tmp_path):
    path = tmp_path / "signal_events.csv"
    engine = SignalStateEngine()
    result = engine.process(_obs())

    written = append_signal_events(path, result.events)
    assert written == len(result.events)

    df = load_signal_events(path)
    assert len(df) == len(result.events)


def test_signal_events_dedup_by_event_id(tmp_path):
    path = tmp_path / "signal_events.csv"
    engine = SignalStateEngine()
    result = engine.process(_obs())

    append_signal_events(path, result.events)
    written_again = append_signal_events(path, result.events)  # same events, same IDs
    assert written_again == 0


def test_snapshot_round_trip_and_dedup(tmp_path):
    path = tmp_path / "snapshots.csv"
    engine = SignalStateEngine()
    result = engine.process(_obs())

    append_signal_snapshot(path, result.state)
    written_again = append_signal_snapshot(path, result.state)  # same ticker+signal_version
    assert written_again == 0

    df = load_signal_snapshots(path)
    assert len(df) == 1
    assert df.iloc[0]["ticker"] == TICKER


def test_restart_recovery_round_trip(tmp_path):
    path = tmp_path / "snapshots.csv"
    engine = SignalStateEngine()
    result1 = engine.process(_obs(minute_offset=0))
    append_signal_snapshot(path, result1.state)
    result2 = engine.process(_obs(signal=0.5, minute_offset=5))
    append_signal_snapshot(path, result2.state)

    # Simulate a restart: a fresh engine with an empty in-memory cache.
    fresh_engine = SignalStateEngine()
    assert fresh_engine.current_state(TICKER) is None

    recovered = latest_snapshot_per_ticker(path)
    assert TICKER in recovered
    for state in recovered.values():
        fresh_engine.load_state(state)

    # The recovered state is the LATEST one (signal_version=2), not the first.
    assert fresh_engine.current_state(TICKER).signal_version == 2
    assert fresh_engine.current_state(TICKER).current_signal == 0.5

    # And processing continues seamlessly from there -- not from None/FLAT.
    result3 = fresh_engine.process(_obs(signal=0.5, minute_offset=10))
    assert result3.state.previous_signal == 0.5
    assert result3.state.signal_version == 3


def test_opportunity_events_round_trip(tmp_path):
    path = tmp_path / "opportunity_events.csv"
    from tests.test_intraday_opportunity import _state

    engine = OpportunityEngine()
    candidate = engine.detect(_state())
    append_opportunity_event(path, candidate, BASE_TS)
    engine.reject(candidate, RejectionReason.WEAK_SIGNAL)
    append_opportunity_event(path, candidate, BASE_TS)  # different status -- both rows kept

    df = load_opportunity_events(path)
    assert len(df) == 2
    assert set(df["status"]) == {"DETECTED", "REJECTED"}


def test_position_state_change_round_trip(tmp_path):
    path = tmp_path / "position_changes.csv"
    written = append_position_state_change(path, TICKER, PositionState.FLAT, PositionState.ENTRY_CANDIDATE, BASE_TS, reason="debounced entry")
    assert written == 1

    df = load_position_state_changes(path)
    assert len(df) == 1
    assert df.iloc[0]["from_state"] == "FLAT"
    assert df.iloc[0]["to_state"] == "ENTRY_CANDIDATE"


def test_signal_version_recorded_only_on_actual_version_change(tmp_path):
    path = tmp_path / "signal_versions.csv"
    engine = SignalStateEngine()
    result1 = engine.process(_obs(minute_offset=0, model_version="m1"))
    written1 = maybe_record_signal_version(path, TICKER, None, result1.state, BASE_TS)
    assert written1 == 1  # first-ever record for this ticker is always a version event

    result2 = engine.process(_obs(signal=0.03, minute_offset=5, model_version="m1"))
    written2 = maybe_record_signal_version(path, TICKER, result1.state, result2.state, BASE_TS)
    assert written2 == 0  # same model_version -- routine signal update, not a version change

    result3 = engine.process(_obs(signal=0.04, minute_offset=10, model_version="m2"))
    written3 = maybe_record_signal_version(path, TICKER, result2.state, result3.state, BASE_TS)
    assert written3 == 1  # model_version actually changed

    df = load_signal_versions(path)
    assert len(df) == 2
