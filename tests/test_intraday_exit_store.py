"""Tests for apex.intraday.exit_store persistence (Phase 5, spec section 29)."""

import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.capital import PaperPortfolioLedger
from apex.intraday.entry_store import append_paper_fill, append_paper_order, load_paper_fills, load_paper_orders
from apex.intraday.exit_engine import ExitEngine
from apex.intraday.exit_events import ExitEventType
from apex.intraday.exit_store import (
    append_closed_trade, append_exit_candidates, append_exit_events, load_closed_trades,
    load_exit_candidates, load_exit_events,
)
from apex.intraday.position_registry import PositionRegistry
from apex.intraday.position_state_machine import PositionState
from apex.intraday.signal_state import SignalKind, SignalState

TICKER = "SPY"
NOW = pd.Timestamp("2024-06-10 10:00:00", tz="UTC")


def _state() -> SignalState:
    return SignalState(
        ticker=TICKER, evaluation_timestamp=NOW, data_timestamp=NOW,
        previous_signal=0.5, current_signal=0.3, signal_change=-0.2,
        previous_confidence=0.5, current_confidence=0.5, confidence_change=0.0,
        previous_forecast_vol=0.10, current_forecast_vol=0.10,
        previous_regime="Bull / Low Vol", current_regime="Bear / Low Vol", regime_changed=True,
        position_state=PositionState.EXIT_CANDIDATE, last_action="EXIT_CANDIDATE", last_action_timestamp=NOW,
        signal_version=2, signal_kind=SignalKind.INTRADAY_SIGNAL, model_version="m1", strategy_version="APEX-V1",
        fingerprint="fp-1",
    )


def _bar() -> Bar:
    return Bar(
        ticker=TICKER, interval=BarInterval.FIVE_MINUTES, market_timestamp=NOW, received_timestamp=NOW,
        open=490.0, high=491.0, low=489.0, close=490.0, volume=1_000_000.0,
    )


def _quote() -> Quote:
    return Quote(ticker=TICKER, market_timestamp=NOW, received_timestamp=NOW, last=490.0, bid=489.9, ask=490.1)


def _run_exit():
    ledger = PaperPortfolioLedger(initial_cash=100_000.0)
    ledger.positions[TICKER] = 50.0
    registry = PositionRegistry()
    registry.open_position(
        ticker=TICKER, asset_class="ETF", direction="long", quantity=50.0, contract_multiplier=1.0,
        entry_price=500.0, entry_timestamp=NOW, entry_market_timestamp=NOW, entry_signal=0.5, entry_confidence=0.5,
        entry_regime="Bull / Low Vol", entry_model_version="m1", entry_strategy_version="APEX-V1",
        entry_candidate_id="entry-cand-1", cost_basis=25_000.0,
    )
    engine = ExitEngine(ledger, registry)
    return engine.evaluate(TICKER, _state(), NOW, bar=_bar(), quote=_quote())


def test_exit_events_round_trip_and_dedup(tmp_path):
    path = tmp_path / "exit_events.csv"
    result = _run_exit()

    written = append_exit_events(path, result.events)
    assert written == len(result.events)
    written_again = append_exit_events(path, result.events)
    assert written_again == 0


def test_exit_candidates_persists_only_exit_candidate_events(tmp_path):
    path = tmp_path / "exit_candidates.csv"
    result = _run_exit()

    written = append_exit_candidates(path, result.events)
    candidate_events = [e for e in result.events if e.event_type == ExitEventType.EXIT_CANDIDATE]
    assert written == len(candidate_events)
    assert written >= 1

    df = load_exit_candidates(path)
    assert len(df) == written


def test_closed_trade_round_trip_and_dedup(tmp_path):
    path = tmp_path / "closed_trades.csv"
    result = _run_exit()
    assert result.audit is not None

    written = append_closed_trade(path, result.audit)
    assert written == 1
    written_again = append_closed_trade(path, result.audit)
    assert written_again == 0

    df = load_closed_trades(path)
    assert len(df) == 1
    assert df.iloc[0]["ticker"] == TICKER
    assert df.iloc[0]["entry_candidate_id"] == "entry-cand-1"


def test_exit_orders_and_fills_reuse_entry_store_functions(tmp_path):
    # Confirms apex.intraday.entry_store's PaperOrder/Fill persistence is
    # generic enough to reuse for exit orders too (no duplicate
    # implementation needed) -- just a different file path.
    orders_path = tmp_path / "exit_orders.csv"
    fills_path = tmp_path / "exit_fills.csv"
    result = _run_exit()

    append_paper_order(orders_path, result.order, NOW)
    append_paper_fill(fills_path, result.order.fills[0])

    orders_df = load_paper_orders(orders_path)
    fills_df = load_paper_fills(fills_path)
    assert len(orders_df) == 1
    assert len(fills_df) == 1
    assert orders_df.iloc[0]["direction"] == "sell"
