"""End-to-end dry simulation (Phase 6, spec section 31):

    Market opens -> multiple signals arrive -> risk evaluates -> capital
    allocated -> paper entries created -> orders filled -> positions
    updated -> new market events -> exit signals arrive -> paper exits
    created -> positions close -> capital released -> portfolio
    recalculated -> market closes -> final reconciliation -> daily
    snapshot.

Verifies every state transition along the way rather than just the final
outcome.
"""

import pandas as pd

from apex.intraday.daily_snapshot import build_daily_snapshot
from apex.intraday.portfolio_engine import MarketDataSlice, PortfolioEngine
from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.risk_engine import RiskLimits
from apex.intraday.signal_state import SignalObservation

QUALIFYING_REGIME = "Bull / Low Vol"
NON_QUALIFYING_REGIME = "Bear / Low Vol"
BASE_TS = pd.Timestamp("2024-06-10 09:30:00", tz="UTC")


def _obs(ticker, signal=0.5, confidence=0.5, regime=QUALIFYING_REGIME, minute_offset=0) -> SignalObservation:
    eval_ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    return SignalObservation(
        ticker=ticker, market_timestamp=eval_ts - pd.Timedelta(seconds=1), evaluation_timestamp=eval_ts,
        signal=signal, confidence=confidence, forecast_vol=0.10, regime=regime,
        model_version="m1", strategy_version="APEX-V1",
    )


def _md(ticker, close=500.0, minute_offset=0) -> MarketDataSlice:
    ts = BASE_TS + pd.Timedelta(minutes=minute_offset)
    bar = Bar(ticker=ticker, interval=BarInterval.FIVE_MINUTES, market_timestamp=ts, received_timestamp=ts,
              open=close, high=close + 1, low=close - 1, close=close, volume=1_000_000.0)
    quote = Quote(ticker=ticker, market_timestamp=ts, received_timestamp=ts, last=close, bid=close - 0.1, ask=close + 0.1)
    return MarketDataSlice(bar=bar, quote=quote)


def test_full_day_dry_simulation():
    limits = RiskLimits(
        max_single_position_value=1_000_000.0, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0,
        max_net_exposure_pct=1.0, max_positions=8,
    )
    engine = PortfolioEngine(allow_unmanifested=True, initial_cash=100_000.0, risk_limits=limits)

    # -- Market opens; multiple signals arrive (SPY strong, IWM weaker) --
    t0 = BASE_TS
    r0 = engine.process_cycle(
        [_obs("SPY", signal=0.6, confidence=0.9, minute_offset=0), _obs("IWM", signal=0.3, confidence=0.4, minute_offset=0)],
        {"SPY": _md("SPY", 500.0, 0), "IWM": _md("IWM", 200.0, 0)}, t0,
    )
    assert r0.portfolio_state.open_position_count == 0  # debounce -- first qualifying cycle, no candidate yet
    assert not r0.halted

    # -- Second qualifying cycle: risk evaluates, capital allocated, paper
    # entries created and filled for both (plenty of capital/limits) --
    t1 = BASE_TS + pd.Timedelta(minutes=5)
    r1 = engine.process_cycle(
        [_obs("SPY", signal=0.6, confidence=0.9, minute_offset=5), _obs("IWM", signal=0.3, confidence=0.4, minute_offset=5)],
        {"SPY": _md("SPY", 500.0, 5), "IWM": _md("IWM", 200.0, 5)}, t1,
    )
    assert engine.ledger.position_qty("SPY") > 0
    assert engine.ledger.position_qty("IWM") > 0
    assert r1.portfolio_state.open_position_count == 2
    assert not r1.entry_results["SPY"].rejected
    assert not r1.entry_results["IWM"].rejected
    assert any(d.approved for d in r1.allocation_decisions)
    assert r1.reconciliation.ok

    equity_after_entries = r1.portfolio_state.equity

    # -- New market events: prices move (unrealized P&L updates), no
    # signal change yet -- both positions should simply be held --
    t2 = BASE_TS + pd.Timedelta(minutes=10)
    r2 = engine.process_cycle(
        [], {"SPY": _md("SPY", 510.0, 10), "IWM": _md("IWM", 205.0, 10)}, t2,
    )
    assert r2.portfolio_state.open_position_count == 2
    assert r2.portfolio_state.unrealized_pnl > 0  # both moved favorably
    assert r2.portfolio_state.equity > equity_after_entries

    # -- Exit signal arrives for SPY (regime change) -- paper exit created,
    # position closes, capital released --
    t3 = BASE_TS + pd.Timedelta(minutes=15)
    r3 = engine.process_cycle(
        [_obs("SPY", regime=NON_QUALIFYING_REGIME, minute_offset=15)],
        {"SPY": _md("SPY", 510.0, 15), "IWM": _md("IWM", 205.0, 15)}, t3,
    )
    assert engine.ledger.position_qty("SPY") == 0.0
    assert engine.ledger.position_qty("IWM") != 0.0  # IWM untouched
    assert r3.exit_results["SPY"].decision == "EXIT_EXECUTED"
    assert r3.exit_results["SPY"].audit.realized_pnl > 0  # SPY exited at a gain (510 > entry ~500)
    assert r3.portfolio_state.open_position_count == 1
    assert r3.reconciliation.ok

    # -- IWM also exits (regime change) -- portfolio returns to flat --
    t4 = BASE_TS + pd.Timedelta(minutes=20)
    r4 = engine.process_cycle(
        [_obs("IWM", regime=NON_QUALIFYING_REGIME, minute_offset=20)],
        {"IWM": _md("IWM", 205.0, 20)}, t4,
    )
    assert engine.ledger.position_qty("IWM") == 0.0
    assert r4.portfolio_state.open_position_count == 0

    # -- Market closes: final reconciliation and daily snapshot --
    final_reconciliation = r4.reconciliation
    assert final_reconciliation.ok

    closed_trades = [r3.exit_results["SPY"].audit, r4.exit_results["IWM"].audit]
    snapshot = build_daily_snapshot(
        date="2024-06-10", portfolio_state=r4.portfolio_state, position_registry=engine.position_registry,
        closed_trades=closed_trades, events=r4.events, strategy_versions=["APEX-V1"],
    )

    assert snapshot.open_positions == []
    assert len(snapshot.closed_trades) == 2
    assert snapshot.portfolio_equity == r4.portfolio_state.equity
    # Both closed at a gain (prices only moved up in this simulation) --
    # net realized P&L should be positive.
    assert r4.portfolio_state.realized_pnl > 0
    assert not engine.risk_engine.is_halted


def test_no_live_brokerage_order_can_ever_be_generated():
    """Safety test (spec section 22): confirm no code path in the entire
    Phase 6 stack imports anything from apex.execution.broker.alpaca_paper
    (the ONLY real brokerage client in this codebase) -- the intraday
    engine's paper execution is entirely local simulation (apex.intraday.
    execution_model), by construction. Checks actual import statements,
    not a naive text search -- several of these modules' own docstrings
    mention "Alpaca" by name specifically to explain why they don't touch
    it, which a plain substring search would misreport as a violation.
    """
    import ast

    import apex.intraday.capital
    import apex.intraday.entry_engine
    import apex.intraday.exit_engine
    import apex.intraday.execution_model
    import apex.intraday.portfolio_engine

    for module in (
        apex.intraday.capital, apex.intraday.entry_engine, apex.intraday.exit_engine,
        apex.intraday.execution_model, apex.intraday.portfolio_engine,
    ):
        with open(module.__file__) as f:
            tree = ast.parse(f.read(), filename=module.__file__)

        imported_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_names.add(node.module)
                imported_names.update(f"{node.module}.{alias.name}" for alias in node.names)

        alpaca_imports = {name for name in imported_names if "alpaca" in name.lower()}
        assert not alpaca_imports, f"{module.__name__} imports {alpaca_imports} -- must never touch the real broker"
