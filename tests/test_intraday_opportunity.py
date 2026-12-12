"""Tests for apex.intraday.opportunity."""

import pandas as pd
import pytest

from apex.intraday.opportunity import (
    InvalidOpportunityTransitionError, OpportunityCandidate, OpportunityConfig, OpportunityEngine,
    OpportunityStatus, RejectionReason, rank_candidates, transition_opportunity,
)
from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_state import SignalKind, SignalState

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _state(ticker="SPY", signal=0.3, confidence=0.6, evaluation_timestamp=NOW, fingerprint="fp1") -> SignalState:
    return SignalState(
        ticker=ticker, evaluation_timestamp=evaluation_timestamp, data_timestamp=evaluation_timestamp,
        previous_signal=None, current_signal=signal, signal_change=None,
        previous_confidence=None, current_confidence=confidence, confidence_change=None,
        previous_forecast_vol=None, current_forecast_vol=0.10,
        previous_regime=None, current_regime="Bull / Low Vol", regime_changed=False,
        position_state=PositionState.FLAT, last_action="ENTRY_CANDIDATE", last_action_timestamp=evaluation_timestamp,
        signal_version=1, signal_kind=SignalKind.INTRADAY_SIGNAL, model_version="m1", strategy_version="APEX-V1",
        fingerprint=fingerprint,
    )


# -- Lifecycle transitions ----------------------------------------------

def test_detect_starts_at_detected():
    engine = OpportunityEngine()
    candidate = engine.detect(_state())
    assert candidate.status == OpportunityStatus.DETECTED


def test_full_lifecycle_detected_to_executed_to_closed():
    engine = OpportunityEngine()
    candidate = engine.detect(_state())
    engine.approve(candidate)
    assert candidate.status == OpportunityStatus.APPROVED
    engine.execute(candidate)
    assert candidate.status == OpportunityStatus.EXECUTED
    engine.close(candidate)
    assert candidate.status == OpportunityStatus.CLOSED


def test_reject_from_detected_with_reason():
    engine = OpportunityEngine()
    candidate = engine.detect(_state())
    engine.reject(candidate, RejectionReason.WEAK_SIGNAL)

    assert candidate.status == OpportunityStatus.REJECTED
    assert candidate.rejection_reason == RejectionReason.WEAK_SIGNAL


def test_invalid_transition_rejected():
    candidate = OpportunityCandidate(
        candidate_id="c1", ticker="SPY", created_at=NOW, signal=0.3, confidence=0.6, regime="Bull / Low Vol",
        expected_return=0.3, risk=None, current_position=PositionState.FLAT, portfolio_weight=None,
        liquidity_state=None, status=OpportunityStatus.CLOSED, fingerprint="fp1",
    )
    # Closed candidates are terminal -- cannot go back to APPROVED.
    with pytest.raises(InvalidOpportunityTransitionError):
        transition_opportunity(candidate, OpportunityStatus.APPROVED)


def test_terminal_statuses_reject_every_further_transition():
    for terminal in (OpportunityStatus.REJECTED, OpportunityStatus.EXPIRED, OpportunityStatus.CLOSED):
        candidate = OpportunityCandidate(
            candidate_id="c1", ticker="SPY", created_at=NOW, signal=0.3, confidence=0.6, regime="Bull / Low Vol",
            expected_return=0.3, risk=None, current_position=PositionState.FLAT, portfolio_weight=None,
            liquidity_state=None, status=terminal, fingerprint="fp1",
        )
        with pytest.raises(InvalidOpportunityTransitionError):
            transition_opportunity(candidate, OpportunityStatus.DETECTED)


# -- Candidate expiration (TTL) -------------------------------------------

def test_candidate_expires_after_ttl():
    engine = OpportunityEngine(config=OpportunityConfig(ttl_seconds=900))
    candidate = engine.detect(_state(evaluation_timestamp=NOW))

    still_fresh = engine.sweep_expired(NOW + pd.Timedelta(minutes=10))
    assert still_fresh == []
    assert candidate.status == OpportunityStatus.DETECTED

    expired = engine.sweep_expired(NOW + pd.Timedelta(minutes=16))
    assert candidate in expired
    assert candidate.status == OpportunityStatus.EXPIRED


def test_sweep_does_not_touch_terminal_candidates():
    engine = OpportunityEngine(config=OpportunityConfig(ttl_seconds=1))
    candidate = engine.detect(_state(evaluation_timestamp=NOW))
    engine.reject(candidate, RejectionReason.LOW_CONFIDENCE)

    engine.sweep_expired(NOW + pd.Timedelta(hours=1))
    assert candidate.status == OpportunityStatus.REJECTED  # unchanged, not EXPIRED


# -- Multiple simultaneous candidates / ranking -----------------------------

def test_rank_candidates_orders_by_signal_times_confidence():
    weak = OpportunityCandidate(
        candidate_id="weak", ticker="IWM", created_at=NOW, signal=0.1, confidence=0.2, regime="Bull / Low Vol",
        expected_return=0.1, risk=None, current_position=PositionState.FLAT, portfolio_weight=None,
        liquidity_state=None, status=OpportunityStatus.DETECTED, fingerprint="f1",
    )
    strong = OpportunityCandidate(
        candidate_id="strong", ticker="SPY", created_at=NOW, signal=0.5, confidence=0.8, regime="Bull / Low Vol",
        expected_return=0.5, risk=None, current_position=PositionState.FLAT, portfolio_weight=None,
        liquidity_state=None, status=OpportunityStatus.DETECTED, fingerprint="f2",
    )
    ranked = rank_candidates([weak, strong])
    assert ranked[0] is strong
    assert ranked[1] is weak


def test_rank_active_excludes_terminal_candidates():
    engine = OpportunityEngine()
    active = engine.detect(_state(ticker="SPY", signal=0.5, confidence=0.8, fingerprint="f1"))
    rejected = engine.detect(_state(ticker="IWM", signal=0.9, confidence=0.9, fingerprint="f2"))
    engine.reject(rejected, RejectionReason.OTHER)

    ranked = engine.rank_active()
    assert ranked == [active]


def test_multiple_simultaneous_candidates_ranked_deterministically():
    engine = OpportunityEngine()
    a = engine.detect(_state(ticker="XLF", signal=0.4, confidence=0.5, fingerprint="a"))
    b = engine.detect(_state(ticker="VEA", signal=0.4, confidence=0.5, fingerprint="b"))
    c = engine.detect(_state(ticker="TLT", signal=0.6, confidence=0.7, fingerprint="c"))

    ranked = engine.rank_active()
    assert ranked[0] is c  # highest score
    # a and b tie on score -- broken alphabetically by ticker (TLT already first).
    assert [cand.ticker for cand in ranked[1:]] == ["VEA", "XLF"]


# -- Signal-to-trade traceability -------------------------------------------

def test_build_trace_captures_full_context():
    from apex.intraday.opportunity import build_trace

    engine = OpportunityEngine()
    state = _state()
    candidate = engine.detect(state)
    trace = build_trace(state, candidate=candidate, trade_id="trade-1")

    assert trace.signal_id == state.fingerprint
    assert trace.candidate_id == candidate.candidate_id
    assert trace.trade_id == "trade-1"
    assert trace.strategy_version == "APEX-V1"
