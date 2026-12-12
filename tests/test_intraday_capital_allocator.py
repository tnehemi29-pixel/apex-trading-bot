"""Tests for apex.intraday.capital_allocator.CapitalAllocator."""

import pandas as pd

from apex.intraday.capital_allocator import AllocationRequest, CapitalAllocator
from apex.intraday.opportunity import OpportunityCandidate, OpportunityStatus
from apex.intraday.portfolio_state import PortfolioState, RiskState, TradingState
from apex.intraday.position_state_machine import PositionState
from apex.intraday.risk_engine import RiskEngine, RiskLimits
from apex.intraday.signal_state import SignalKind, SignalState

NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _portfolio_state(equity=100_000.0, available_cash=100_000.0) -> PortfolioState:
    return PortfolioState(
        portfolio_id="p1", timestamp=NOW, cash=available_cash, reserved_cash=0.0, available_cash=available_cash,
        gross_exposure=0.0, net_exposure=0.0, equity=equity, unrealized_pnl=0.0, realized_pnl=0.0, total_pnl=0.0,
        daily_pnl=0.0, peak_equity=equity, drawdown=0.0, open_position_count=0, long_exposure=0.0,
        short_exposure=0.0, options_exposure=0.0, etf_exposure=0.0, risk_state=RiskState.NORMAL,
        trading_state=TradingState.ACTIVE,
    )


def _candidate(ticker, signal, confidence, candidate_id) -> OpportunityCandidate:
    return OpportunityCandidate(
        candidate_id=candidate_id, ticker=ticker, created_at=NOW, signal=signal, confidence=confidence,
        regime="Bull / Low Vol", expected_return=signal, risk=None, current_position=PositionState.FLAT,
        portfolio_weight=None, liquidity_state=None, status=OpportunityStatus.DETECTED, fingerprint=f"fp-{ticker}",
    )


def _signal_state(ticker) -> SignalState:
    return SignalState(
        ticker=ticker, evaluation_timestamp=NOW, data_timestamp=NOW, previous_signal=None, current_signal=0.3,
        signal_change=None, previous_confidence=None, current_confidence=0.5, confidence_change=None,
        previous_forecast_vol=None, current_forecast_vol=0.10, previous_regime=None, current_regime="Bull / Low Vol",
        regime_changed=False, position_state=PositionState.ENTRY_CANDIDATE, last_action="ENTRY_CANDIDATE",
        last_action_timestamp=NOW, signal_version=1, signal_kind=SignalKind.INTRADAY_SIGNAL, model_version="m1",
        strategy_version="APEX-V1", fingerprint=f"fp-{ticker}",
    )


def _request(ticker, signal, confidence, notional, candidate_id=None) -> AllocationRequest:
    cid = candidate_id or f"cand-{ticker}"
    return AllocationRequest(
        candidate=_candidate(ticker, signal, confidence, cid), signal_state=_signal_state(ticker),
        asset_class="ETF", direction="long", requested_notional=notional, data_age_seconds=10,
    )


def test_single_candidate_within_limits_is_approved():
    allocator = CapitalAllocator(RiskEngine())
    decisions = allocator.allocate([_request("SPY", 0.5, 0.5, 20_000.0)], _portfolio_state(), [])

    assert len(decisions) == 1
    assert decisions[0].approved
    assert decisions[0].approved_value == 20_000.0
    assert decisions[0].rejected_value == 0.0


def test_competing_candidates_ranked_by_signal_strength_higher_wins_capital():
    # Both want the full $60,000 available cash; only the stronger signal
    # should get it, given max_single_position_value doesn't itself block
    # either individually.
    limits = RiskLimits(max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0)
    allocator = CapitalAllocator(RiskEngine(limits))
    weak = _request("IWM", signal=0.2, confidence=0.3, notional=60_000.0, candidate_id="cand-iwm")
    strong = _request("SPY", signal=0.6, confidence=0.9, notional=60_000.0, candidate_id="cand-spy")

    decisions = allocator.allocate([weak, strong], _portfolio_state(available_cash=60_000.0), [])
    by_ticker = {d.ticker: d for d in decisions}

    assert by_ticker["SPY"].approved  # higher signal*confidence score
    assert not by_ticker["IWM"].approved  # no cash left after SPY claimed it


def test_second_candidate_rejected_for_insufficient_capital_after_first_approved():
    limits = RiskLimits(max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0)
    allocator = CapitalAllocator(RiskEngine(limits))
    a = _request("SPY", 0.6, 0.9, 60_000.0, candidate_id="cand-a")
    b = _request("IWM", 0.5, 0.8, 60_000.0, candidate_id="cand-b")

    decisions = allocator.allocate([a, b], _portfolio_state(available_cash=100_000.0), [])
    approved = [d for d in decisions if d.approved]
    rejected = [d for d in decisions if not d.approved]

    assert len(approved) == 1
    assert len(rejected) == 1
    assert approved[0].ticker == "SPY"  # higher score


def test_position_limit_applies_across_the_same_batch():
    limits = RiskLimits(max_positions=1, max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0)
    allocator = CapitalAllocator(RiskEngine(limits))
    a = _request("SPY", 0.6, 0.9, 10_000.0, candidate_id="cand-a")
    b = _request("IWM", 0.5, 0.8, 10_000.0, candidate_id="cand-b")

    decisions = allocator.allocate([a, b], _portfolio_state(), [])
    approved = [d for d in decisions if d.approved]
    assert len(approved) == 1  # the second candidate sees max_positions already reached by the first


def test_all_candidates_rejected_when_zero_cash_available():
    allocator = CapitalAllocator(RiskEngine())
    decisions = allocator.allocate(
        [_request("SPY", 0.5, 0.5, 10_000.0)], _portfolio_state(available_cash=0.0), [],
    )
    assert not decisions[0].approved
    assert decisions[0].rejected_value == 10_000.0


def test_empty_request_list_returns_empty_decisions():
    allocator = CapitalAllocator(RiskEngine())
    assert allocator.allocate([], _portfolio_state(), []) == []


def test_multiple_assets_triggering_simultaneously_all_fit_within_capacity():
    limits = RiskLimits(max_positions=8, max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0)
    allocator = CapitalAllocator(RiskEngine(limits))
    requests = [
        _request("SPY", 0.6, 0.9, 10_000.0, candidate_id="cand-spy"),
        _request("IWM", 0.5, 0.8, 10_000.0, candidate_id="cand-iwm"),
        _request("XLF", 0.4, 0.7, 10_000.0, candidate_id="cand-xlf"),
    ]
    decisions = allocator.allocate(requests, _portfolio_state(available_cash=100_000.0), [])
    assert all(d.approved for d in decisions)
