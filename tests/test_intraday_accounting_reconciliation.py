"""Regression tests for two accounting bugs found by Phase 7's audit:

1. Entry fees were never part of realized P&L, so reported total P&L
   exceeded the true cash result of a round trip by exactly the entry fees.
2. A short entry (a sale) credited cash with `gross + fees` instead of
   `gross - fees`.

The invariant pinned here: for any sequence of fills, portfolio
`equity - initial_cash == realized_pnl + unrealized_pnl` exactly.
"""

import pandas as pd
import pytest

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.portfolio_engine import MarketDataSlice, PortfolioEngine
from apex.intraday.risk_engine import RiskLimits
from apex.intraday.signal_state import SignalObservation

BASE = pd.Timestamp("2024-06-10 09:35:00", tz="UTC")
INITIAL = 100_000.0


def _obs(signal, regime="Bull / Low Vol", minute=0):
    ts = BASE + pd.Timedelta(minutes=minute)
    return SignalObservation(
        ticker="SPY", market_timestamp=ts - pd.Timedelta(seconds=1), evaluation_timestamp=ts, signal=signal,
        confidence=0.5, forecast_vol=0.10, regime=regime, model_version="m1", strategy_version="APEX-V1",
    )


def _md(close, minute):
    ts = BASE + pd.Timedelta(minutes=minute)
    bar = Bar("SPY", BarInterval.FIVE_MINUTES, ts, ts, close, close + 1, close - 1, close, 1_000_000.0)
    return {"SPY": MarketDataSlice(bar=bar, quote=Quote("SPY", ts, ts, close, close - 0.1, close + 0.1))}


def _engine():
    limits = RiskLimits(max_single_position_value=1e6, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0,
                        max_net_exposure_pct=1.0)
    return PortfolioEngine(allow_unmanifested=True, initial_cash=INITIAL, risk_limits=limits)


def _round_trip(signal, entry_close, exit_close):
    engine = _engine()
    engine.process_cycle([_obs(signal, minute=0)], _md(entry_close, 0), BASE)
    r1 = engine.process_cycle([_obs(signal, minute=5)], _md(entry_close, 5), BASE + pd.Timedelta(minutes=5))
    assert not r1.entry_results["SPY"].rejected
    return engine, r1


@pytest.mark.parametrize("signal", [0.5, -0.5])
def test_open_position_pnl_reconciles_to_equity(signal):
    engine, r1 = _round_trip(signal, 500.0, 500.0)
    s = r1.portfolio_state
    assert s.equity - INITIAL == pytest.approx(s.realized_pnl + s.unrealized_pnl, abs=0.02)


@pytest.mark.parametrize("signal,exit_close", [(0.5, 510.0), (0.5, 490.0), (-0.5, 490.0), (-0.5, 510.0)])
def test_closed_round_trip_pnl_reconciles_to_equity(signal, exit_close):
    engine, _ = _round_trip(signal, 500.0, exit_close)
    r3 = engine.process_cycle(
        [_obs(signal, regime="Bear / Low Vol", minute=10)], _md(exit_close, 10), BASE + pd.Timedelta(minutes=10),
    )
    s = r3.portfolio_state
    assert r3.exit_results["SPY"].decision == "EXIT_EXECUTED"
    assert s.open_position_count == 0
    assert s.equity - INITIAL == pytest.approx(s.realized_pnl, abs=0.02)
    assert s.total_pnl == pytest.approx(s.equity - INITIAL, abs=0.02)


def test_realized_pnl_includes_entry_fees():
    engine, r1 = _round_trip(0.5, 500.0, 500.0)
    entry_fees = r1.entry_results["SPY"].audit.fees
    r3 = engine.process_cycle(
        [_obs(0.5, regime="Bear / Low Vol", minute=10)], _md(500.0, 10), BASE + pd.Timedelta(minutes=10),
    )
    audit = r3.exit_results["SPY"].audit
    price_pnl = (audit.exit_price - audit.entry_price) * audit.quantity_exited
    assert audit.realized_pnl == pytest.approx(price_pnl - audit.fees - entry_fees)


def test_short_entry_deducts_fees_from_proceeds():
    engine, r1 = _round_trip(-0.5, 500.0, 500.0)
    audit = r1.entry_results["SPY"].audit
    gross = audit.position_size * audit.fill_price
    # Selling yields gross minus fees, never gross plus fees.
    assert engine.ledger.cash == pytest.approx(INITIAL + gross - audit.fees)
    assert audit.direction == "short"
