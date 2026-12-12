"""Integration tests for apex.intraday.portfolio_engine.PortfolioEngine --
the Phase 6 coordinator tying Phases 1-5 together.
"""

import pandas as pd
import pytest

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.portfolio_engine import MarketDataSlice, PortfolioEngine
from apex.intraday.portfolio_events import PortfolioEventType
from apex.intraday.risk_engine import RiskLimits
from apex.intraday.signal_state import SignalObservation

QUALIFYING_REGIME = "Bull / Low Vol"
NON_QUALIFYING_REGIME = "Bear / Low Vol"
BASE_TS = pd.Timestamp("2024-06-10 09:35:00", tz="UTC")


def _obs(ticker, signal=0.5, confidence=0.5, regime=QUALIFYING_REGIME, minute_offset=0, forecast_vol=0.10) -> SignalObservation:
    eval_ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    return SignalObservation(
        ticker=ticker, market_timestamp=eval_ts - pd.Timedelta(seconds=1), evaluation_timestamp=eval_ts,
        signal=signal, confidence=confidence, forecast_vol=forecast_vol, regime=regime,
        model_version="m1", strategy_version="APEX-V1",
    )


def _bar(ticker, close=500.0, volume=1_000_000.0, minute_offset=0) -> Bar:
    ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    return Bar(
        ticker=ticker, interval=BarInterval.FIVE_MINUTES, market_timestamp=ts, received_timestamp=ts,
        open=close, high=close + 1, low=close - 1, close=close, volume=volume,
    )


def _quote(ticker, bid=499.9, ask=500.1, minute_offset=0) -> Quote:
    ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    return Quote(ticker=ticker, market_timestamp=ts, received_timestamp=ts, last=(bid + ask) / 2, bid=bid, ask=ask)


def _md(ticker, close=500.0, minute_offset=0) -> MarketDataSlice:
    return MarketDataSlice(bar=_bar(ticker, close=close, minute_offset=minute_offset), quote=_quote(ticker, minute_offset=minute_offset))


def _generous_limits() -> RiskLimits:
    return RiskLimits(
        max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0,
        max_net_exposure_pct=1.0,
    )


# -- Startup / empty cycle ------------------------------------------------

def test_empty_cycle_produces_a_clean_snapshot():
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0)
    result = engine.process_cycle([], {}, BASE_TS)

    assert result.portfolio_state.equity == 100_000.0
    assert result.portfolio_state.open_position_count == 0
    assert not result.halted
    assert result.reconciliation.ok


# -- Full entry pipeline (debounce requires 2 qualifying cycles) ------------

def test_entry_after_debounce_confirmations_executes_through_full_pipeline():
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=_generous_limits())

    # Cycle 1: first qualifying observation -- debounce streak 1, no candidate yet.
    r1 = engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS)
    assert engine.ledger.position_qty("SPY") == 0.0

    # Cycle 2: second qualifying observation -- debounce satisfied, ENTRY_CANDIDATE, allocated, executed.
    now2 = BASE_TS + pd.Timedelta(minutes=5)
    r2 = engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, now2)

    assert engine.ledger.position_qty("SPY") != 0.0
    assert "SPY" in r2.entry_results
    assert not r2.entry_results["SPY"].rejected
    assert r2.portfolio_state.open_position_count == 1
    assert any(e.event_type == PortfolioEventType.ALLOCATION_APPROVED for e in r2.events)
    assert any(e.event_type == PortfolioEventType.CAPITAL_RESERVED for e in r2.events)


# -- Exit via full pipeline (regime change) ---------------------------------

def test_exit_after_regime_change_executes_through_full_pipeline():
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=_generous_limits())
    engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS)
    now2 = BASE_TS + pd.Timedelta(minutes=5)
    engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, now2)
    assert engine.ledger.position_qty("SPY") != 0.0

    now3 = BASE_TS + pd.Timedelta(minutes=10)
    r3 = engine.process_cycle(
        [_obs("SPY", regime=NON_QUALIFYING_REGIME, minute_offset=10)], {"SPY": _md("SPY", minute_offset=10)}, now3,
    )

    assert engine.ledger.position_qty("SPY") == 0.0
    assert "SPY" in r3.exit_results
    assert r3.exit_results["SPY"].decision == "EXIT_EXECUTED"
    assert r3.portfolio_state.open_position_count == 0


# -- Exit processed before entry within the same cycle -----------------------

def test_exit_frees_capital_for_entry_within_same_cycle():
    limits = RiskLimits(
        max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0,
        max_net_exposure_pct=1.0, max_positions=1,  # only one position at a time -- forces the exit-then-entry ordering to matter
    )
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=limits)
    engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS)
    engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, BASE_TS + pd.Timedelta(minutes=5))
    assert engine.ledger.position_qty("SPY") != 0.0

    # Build IWM up to its own debounce-satisfied ENTRY_CANDIDATE state
    # while SPY is still held (won't execute yet -- max_positions=1).
    engine.process_cycle([_obs("IWM", minute_offset=10)], {"IWM": _md("IWM", minute_offset=10)}, BASE_TS + pd.Timedelta(minutes=10))
    now4 = BASE_TS + pd.Timedelta(minutes=15)
    # Same cycle: SPY exits (regime change) AND IWM's second qualifying
    # observation arrives -- IWM should be able to enter in this SAME
    # cycle because SPY's exit is processed first.
    r4 = engine.process_cycle(
        [
            _obs("SPY", regime=NON_QUALIFYING_REGIME, minute_offset=15),
            _obs("IWM", minute_offset=15),
        ],
        {"SPY": _md("SPY", minute_offset=15), "IWM": _md("IWM", minute_offset=15)},
        now4,
    )

    assert engine.ledger.position_qty("SPY") == 0.0
    assert engine.ledger.position_qty("IWM") != 0.0
    assert "SPY" in r4.exit_results
    assert "IWM" in r4.entry_results
    assert not r4.entry_results["IWM"].rejected


# -- Competing signals for the same capital ----------------------------------

def test_competing_signals_only_stronger_one_gets_capital():
    limits = RiskLimits(
        max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0,
        max_net_exposure_pct=1.0,
    )
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=50_000.0, risk_limits=limits)  # tight enough that both can't fit
    engine.process_cycle(
        [_obs("SPY", signal=0.6, confidence=0.9, minute_offset=0), _obs("IWM", signal=0.2, confidence=0.3, minute_offset=0)],
        {"SPY": _md("SPY", minute_offset=0), "IWM": _md("IWM", minute_offset=0)}, BASE_TS,
    )
    now2 = BASE_TS + pd.Timedelta(minutes=5)
    r2 = engine.process_cycle(
        [_obs("SPY", signal=0.6, confidence=0.9, minute_offset=5), _obs("IWM", signal=0.2, confidence=0.3, minute_offset=5)],
        {"SPY": _md("SPY", minute_offset=5), "IWM": _md("IWM", minute_offset=5)}, now2,
    )

    assert not r2.entry_results["SPY"].rejected
    assert r2.entry_results["IWM"].rejected  # weaker signal, capital already claimed by SPY


# -- Risk halt blocks entries but not exits ----------------------------------

def test_risk_halt_blocks_new_entries():
    limits = RiskLimits(max_daily_loss_pct=0.01, risk_halt_enabled=True, max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0)
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=limits)
    engine.ledger.cash = 98_000.0  # simulate a >1% daily loss already realized

    engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS)
    r2 = engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, BASE_TS + pd.Timedelta(minutes=5))

    assert engine.risk_engine.is_halted
    assert r2.halted
    assert engine.ledger.position_qty("SPY") == 0.0  # entry was blocked by the halt


def test_halted_engine_still_processes_exits():
    limits = _generous_limits()
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=limits)
    engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS)
    engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, BASE_TS + pd.Timedelta(minutes=5))
    assert engine.ledger.position_qty("SPY") != 0.0

    engine.risk_engine.halt(BASE_TS, "MANUAL_TEST_HALT")
    now3 = BASE_TS + pd.Timedelta(minutes=10)
    r3 = engine.process_cycle(
        [_obs("SPY", regime=NON_QUALIFYING_REGIME, minute_offset=10)], {"SPY": _md("SPY", minute_offset=10)}, now3,
    )

    assert engine.ledger.position_qty("SPY") == 0.0  # exit still went through despite the halt
    assert r3.exit_results["SPY"].decision == "EXIT_EXECUTED"


# -- Reconciliation clean across a full cycle --------------------------------

def test_reconciliation_stays_clean_across_entry_and_exit():
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=_generous_limits())
    engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS)
    r2 = engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, BASE_TS + pd.Timedelta(minutes=5))
    assert r2.reconciliation.ok

    r3 = engine.process_cycle(
        [_obs("SPY", regime=NON_QUALIFYING_REGIME, minute_offset=10)], {"SPY": _md("SPY", minute_offset=10)}, BASE_TS + pd.Timedelta(minutes=10),
    )
    assert r3.reconciliation.ok


# -- Restart / recovery -------------------------------------------------------

def test_restart_recovery_resumes_from_persisted_signal_state():
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=_generous_limits())
    engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS)
    engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, BASE_TS + pd.Timedelta(minutes=5))
    assert engine.ledger.position_qty("SPY") != 0.0

    persisted_signal_state = engine.signal_state_engine.current_state("SPY")
    persisted_position = engine.position_registry.get("SPY")
    persisted_order = next(o for o in engine.order_history if o.ticker == "SPY")

    # Simulate a fresh process: a brand-new PortfolioEngine, then recover.
    fresh = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=_generous_limits())
    fresh.ledger.cash = engine.ledger.cash
    fresh.ledger.positions["SPY"] = engine.ledger.positions["SPY"]
    fresh.position_registry._positions["SPY"] = persisted_position  # type: ignore[attr-defined]
    fresh.signal_state_engine.load_state(persisted_signal_state)
    fresh.entry_engine.recover_order(persisted_order)
    fresh.exit_engine.recover_order(persisted_order)

    assert fresh.position_registry.get("SPY") is not None
    assert fresh.signal_state_engine.current_state("SPY").position_state.value in ("LONG", "SHORT")

    # A duplicate replay of the same (already-processed) observation must not re-enter.
    replay = fresh.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, BASE_TS + pd.Timedelta(minutes=5))
    assert fresh.ledger.position_qty("SPY") == engine.ledger.positions["SPY"]  # unchanged, no duplicate entry


# -- Market closed blocks both sides -----------------------------------------

def test_market_closed_blocks_new_entries():
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=_generous_limits())
    engine.process_cycle([_obs("SPY", minute_offset=0)], {"SPY": _md("SPY", minute_offset=0)}, BASE_TS, market_open=False)
    r2 = engine.process_cycle([_obs("SPY", minute_offset=5)], {"SPY": _md("SPY", minute_offset=5)}, BASE_TS + pd.Timedelta(minutes=5), market_open=False)

    assert engine.ledger.position_qty("SPY") == 0.0
