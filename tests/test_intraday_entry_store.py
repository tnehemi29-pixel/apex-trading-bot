"""Tests for apex.intraday.entry_store persistence (Phase 4, spec section 31)."""

import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.entry_engine import EntryConfig, EntryEngine
from apex.intraday.entry_store import (
    append_capital_reservation, append_execution_events, append_paper_fill, append_paper_order,
    append_trade_ledger_entry, load_capital_reservations, load_execution_events, load_paper_fills,
    load_paper_orders, load_trade_ledger,
)
from apex.intraday.opportunity import OpportunityCandidate, OpportunityStatus
from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_state import SignalKind, SignalState

TICKER = "SPY"
NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _signal_state() -> SignalState:
    return SignalState(
        ticker=TICKER, evaluation_timestamp=NOW, data_timestamp=NOW,
        previous_signal=None, current_signal=0.02, signal_change=None,
        previous_confidence=None, current_confidence=0.5, confidence_change=None,
        previous_forecast_vol=None, current_forecast_vol=0.10,
        previous_regime=None, current_regime="Bull / Low Vol", regime_changed=False,
        position_state=PositionState.ENTRY_CANDIDATE, last_action="ENTRY_CANDIDATE", last_action_timestamp=NOW,
        signal_version=1, signal_kind=SignalKind.INTRADAY_SIGNAL, model_version="m1", strategy_version="APEX-V1",
        fingerprint="fp1",
    )


def _candidate() -> OpportunityCandidate:
    return OpportunityCandidate(
        candidate_id="cand-1", ticker=TICKER, created_at=NOW, signal=0.02, confidence=0.5,
        regime="Bull / Low Vol", expected_return=0.02, risk=None, current_position=PositionState.FLAT,
        portfolio_weight=None, liquidity_state=None, status=OpportunityStatus.DETECTED, fingerprint="fp1",
        expires_at=NOW + pd.Timedelta(minutes=15),
    )


def _bar() -> Bar:
    return Bar(
        ticker=TICKER, interval=BarInterval.FIVE_MINUTES, market_timestamp=NOW, received_timestamp=NOW,
        open=500.0, high=501.0, low=499.0, close=500.0, volume=1_000_000.0,
    )


def _quote() -> Quote:
    return Quote(ticker=TICKER, market_timestamp=NOW, received_timestamp=NOW, last=500.0, bid=499.9, ask=500.1)


def _run_valid_entry():
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    engine = EntryEngine(ledger)
    return engine.evaluate(_candidate(), _signal_state(), NOW, bar=_bar(), quote=_quote())


def test_paper_order_round_trip_and_dedup(tmp_path):
    path = tmp_path / "orders.csv"
    result = _run_valid_entry()

    written = append_paper_order(path, result.order, NOW)
    assert written == 1
    written_again = append_paper_order(path, result.order, NOW)  # same order_id + status
    assert written_again == 0

    df = load_paper_orders(path)
    assert len(df) == 1
    assert df.iloc[0]["ticker"] == TICKER


def test_paper_fill_round_trip(tmp_path):
    path = tmp_path / "fills.csv"
    result = _run_valid_entry()
    fill = result.order.fills[0]

    written = append_paper_fill(path, fill)
    assert written == 1
    df = load_paper_fills(path)
    assert len(df) == 1
    assert df.iloc[0]["order_id"] == result.order.order_id


def test_execution_events_round_trip_and_dedup(tmp_path):
    path = tmp_path / "events.csv"
    result = _run_valid_entry()

    written = append_execution_events(path, result.events)
    assert written == len(result.events)
    written_again = append_execution_events(path, result.events)
    assert written_again == 0


def test_capital_reservation_round_trip(tmp_path):
    path = tmp_path / "reservations.csv"
    ledger = PaperPortfolioLedger(initial_cash=10_000.0)
    reservation = ledger.reserve(TICKER, 4_000.0, NOW)

    append_capital_reservation(path, reservation)
    ledger.release(reservation.reservation_id)
    append_capital_reservation(path, reservation)  # different status -- both rows kept

    df = load_capital_reservations(path)
    assert len(df) == 2
    assert set(df["status"]) == {"ACTIVE", "RELEASED"}


def test_trade_ledger_entry_round_trip_and_dedup(tmp_path):
    path = tmp_path / "trade_ledger.csv"
    result = _run_valid_entry()
    assert result.audit is not None

    written = append_trade_ledger_entry(path, result.audit)
    assert written == 1
    written_again = append_trade_ledger_entry(path, result.audit)  # same candidate_id
    assert written_again == 0

    df = load_trade_ledger(path)
    assert len(df) == 1
    assert df.iloc[0]["ticker"] == TICKER
    assert df.iloc[0]["reason"] == "ENTRY_EXECUTED"
