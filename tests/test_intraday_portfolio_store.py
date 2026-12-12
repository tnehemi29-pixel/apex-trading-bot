"""Tests for apex.intraday.portfolio_store and apex.intraday.daily_snapshot."""

import pandas as pd

from apex.intraday.daily_snapshot import build_daily_snapshot
from apex.intraday.portfolio_engine import MarketDataSlice, PortfolioEngine
from apex.intraday.portfolio_store import (
    append_allocation_decisions, append_portfolio_events, append_portfolio_state,
    append_reconciliation_result, append_risk_decision, load_allocation_decisions,
    load_portfolio_events, load_portfolio_states, load_reconciliation_results,
)
from apex.intraday.risk_engine import RiskDecision, RiskLimits
from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.signal_state import SignalObservation

BASE_TS = pd.Timestamp("2024-06-10 09:35:00", tz="UTC")


def _obs(ticker, minute_offset=0) -> SignalObservation:
    eval_ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    return SignalObservation(
        ticker=ticker, market_timestamp=eval_ts - pd.Timedelta(seconds=1), evaluation_timestamp=eval_ts,
        signal=0.5, confidence=0.5, forecast_vol=0.10, regime="Bull / Low Vol",
        model_version="m1", strategy_version="APEX-V1",
    )


def _md(ticker, minute_offset=0) -> MarketDataSlice:
    ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    bar = Bar(ticker=ticker, interval=BarInterval.FIVE_MINUTES, market_timestamp=ts, received_timestamp=ts,
              open=500.0, high=501.0, low=499.0, close=500.0, volume=1_000_000.0)
    quote = Quote(ticker=ticker, market_timestamp=ts, received_timestamp=ts, last=500.0, bid=499.9, ask=500.1)
    return MarketDataSlice(bar=bar, quote=quote)


def _run_engine():
    limits = RiskLimits(max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0)
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=limits)
    engine.process_cycle([_obs("SPY", 0)], {"SPY": _md("SPY", 0)}, BASE_TS)
    result = engine.process_cycle([_obs("SPY", 5)], {"SPY": _md("SPY", 5)}, BASE_TS + pd.Timedelta(minutes=5))
    return engine, result


def test_portfolio_state_round_trip_and_dedup(tmp_path):
    path = tmp_path / "states.csv"
    _, result = _run_engine()

    written = append_portfolio_state(path, result.portfolio_state)
    assert written == 1
    written_again = append_portfolio_state(path, result.portfolio_state)
    assert written_again == 0

    df = load_portfolio_states(path)
    assert len(df) == 1
    assert df.iloc[0]["portfolio_id"] == result.portfolio_state.portfolio_id


def test_portfolio_events_round_trip_and_dedup(tmp_path):
    path = tmp_path / "events.csv"
    _, result = _run_engine()

    written = append_portfolio_events(path, result.events)
    assert written == len(result.events)
    written_again = append_portfolio_events(path, result.events)
    assert written_again == 0


def test_allocation_decisions_round_trip(tmp_path):
    path = tmp_path / "allocations.csv"
    _, result = _run_engine()

    written = append_allocation_decisions(path, result.allocation_decisions, BASE_TS)
    assert written == len(result.allocation_decisions)
    df = load_allocation_decisions(path)
    assert len(df) == len(result.allocation_decisions)


def test_risk_decision_round_trip(tmp_path):
    path = tmp_path / "risk_decisions.csv"
    decision = RiskDecision(approved=True, current_exposure=0.0, projected_exposure=1000.0, requested_exposure=1000.0)

    written = append_risk_decision(path, "SPY", decision, BASE_TS)
    assert written == 1
    written_again = append_risk_decision(path, "SPY", decision, BASE_TS)
    assert written_again == 0


def test_reconciliation_result_round_trip(tmp_path):
    path = tmp_path / "reconciliation.csv"
    _, result = _run_engine()

    written = append_reconciliation_result(path, result.reconciliation)
    assert written == 1

    df = load_reconciliation_results(path)
    assert bool(df.iloc[0]["ok"]) == result.reconciliation.ok


def test_daily_snapshot_reflects_open_position():
    engine, result = _run_engine()
    snapshot = build_daily_snapshot(
        date="2024-06-10", portfolio_state=result.portfolio_state, position_registry=engine.position_registry,
        closed_trades=[], events=result.events, strategy_versions=["APEX-V1"],
    )

    assert snapshot.date == "2024-06-10"
    assert len(snapshot.open_positions) == 1
    assert snapshot.open_positions[0]["ticker"] == "SPY"
    assert snapshot.strategy_versions == ["APEX-V1"]
    assert snapshot.system_version == "APEX-INTRADAY-V1-PHASE6"
