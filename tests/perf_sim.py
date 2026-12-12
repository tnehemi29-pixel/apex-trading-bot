"""Deterministic paper-trading driver for Phase 7 tests: runs the real
PortfolioEngine cycle by cycle and persists every record through the real
store functions (trade ledger, closed trades, portfolio state, position
snapshots), exactly as a live orchestration loop would.
"""

from pathlib import Path

import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.entry_store import append_trade_ledger_entry
from apex.intraday.exit_store import append_closed_trade
from apex.intraday.portfolio_engine import MarketDataSlice, PortfolioEngine
from apex.intraday.portfolio_store import append_portfolio_state, append_position_snapshots
from apex.intraday.risk_engine import RiskLimits
from apex.intraday.signal_state import SignalObservation

BULL = "Bull / Low Vol"
BEAR = "Bear / Low Vol"
START = pd.Timestamp("2024-06-10 13:35:00", tz="UTC")  # 09:35 America/New_York


def obs(ticker, signal, ts, regime=BULL, confidence=0.5, model="m1", strategy="APEX-V1", forecast_vol=0.10):
    return SignalObservation(
        ticker=ticker, market_timestamp=ts - pd.Timedelta(seconds=1), evaluation_timestamp=ts, signal=signal,
        confidence=confidence, forecast_vol=forecast_vol, regime=regime, model_version=model, strategy_version=strategy,
    )


def market(ticker, close, ts):
    bar = Bar(ticker, BarInterval.FIVE_MINUTES, ts, ts, close, close + 1, close - 1, close, 1_000_000.0)
    return MarketDataSlice(bar=bar, quote=Quote(ticker, ts, ts, close, close - 0.1, close + 0.1))


class Sim:
    def __init__(self, directory: Path, initial_cash=100_000.0):
        self.dir = Path(directory)
        self.initial_cash = initial_cash
        limits = RiskLimits(max_single_position_value=1e6, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0,
                            max_net_exposure_pct=1.0, max_positions=8)
        self.engine = PortfolioEngine(allow_unmanifested=True, initial_cash=initial_cash, risk_limits=limits)
        self.states_path = self.dir / "portfolio_states.csv"
        self.positions_path = self.dir / "position_snapshots.csv"
        self.ledger_path = self.dir / "trade_ledger.csv"
        self.closed_path = self.dir / "closed_trades.csv"
        self.results = []

    def cycle(self, ts, signals: dict, prices: dict, regime=BULL, model="m1"):
        """`signals`: ticker -> signal value (or (signal, regime)); `prices`: ticker -> close."""
        observations = []
        for t, s in signals.items():
            sig, reg = s if isinstance(s, tuple) else (s, regime)
            observations.append(obs(t, sig, ts, regime=reg, model=model))
        data = {t: market(t, p, ts) for t, p in prices.items()}
        r = self.engine.process_cycle(observations, data, ts)
        for res in r.entry_results.values():
            if res.audit is not None and not res.rejected:
                append_trade_ledger_entry(self.ledger_path, res.audit)
        for res in r.exit_results.values():
            if res.audit is not None:
                append_closed_trade(self.closed_path, res.audit)
        append_portfolio_state(self.states_path, r.portfolio_state)
        append_position_snapshots(self.positions_path, r.portfolio_state)
        self.results.append(r)
        return r

    def inputs(self, benchmark_closes=None):
        from apex.performance.engine import load_inputs
        return load_inputs(self.states_path, self.positions_path, self.ledger_path, self.closed_path,
                           benchmark_closes=benchmark_closes, initial_equity=self.initial_cash)
