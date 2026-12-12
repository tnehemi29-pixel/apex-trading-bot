"""Fixtures for Phase 9 tests: an OpsContext with a deterministic clock and a clean repo state, the real V1 baseline
registration, and small deterministic market-data builders (no network, no wall clock)."""

import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.portfolio_engine import MarketDataSlice
from apex.intraday.risk_engine import RiskLimits
from apex.intraday.signal_state import SignalObservation
from apex.ops.context import OpsContext
from apex.ops.repo_state import clean_state
from apex.ops.runtime import PaperRuntime, RuntimeConfig
from apex.ops.v1_baseline import V1_MODEL_VERSION, register_v1_baseline
from apex.research_lab.spec import PeriodSpec  # noqa: F401  (re-exported for tests)

BULL = "Bull / Low Vol"
BEAR = "Bear / Low Vol"
T0 = pd.Timestamp("2024-06-10 13:35:00", tz="UTC")  # 09:35 America/New_York
COMMIT = "0123456789abcdef0123456789abcdef01234567"


class TickClock:
    """Deterministic, strictly increasing wall clock (separate from market time)."""

    def __init__(self, start="2024-06-10 12:00:00"):
        self.t = pd.Timestamp(start, tz="UTC")

    def __call__(self):
        self.t = self.t + pd.Timedelta(seconds=1)
        return self.t


def limits() -> RiskLimits:
    return RiskLimits(max_single_position_value=1e6, max_position_weight_pct=1.0, max_gross_exposure_pct=1.0, max_net_exposure_pct=1.0, max_positions=8)


def make_ops(tmp_path, clock=None, clean=True, env=None) -> OpsContext:
    provider = (lambda: clean_state(COMMIT)) if clean else None
    if not clean:
        from apex.ops.repo_state import RepoState
        provider = lambda: RepoState(COMMIT, False, "d" * 64, 3)  # noqa: E731
    return OpsContext.open(tmp_path / "apex_home", clock or TickClock(), repo_state_provider=provider, env=env if env is not None else {})


def register_baseline(ops: OpsContext, approver="nehemiah"):
    return register_v1_baseline(ops.gov, ops.configs, approver)


def obs(ticker, signal, ts, regime=BULL, confidence=0.5, model=V1_MODEL_VERSION, strategy="APEX-V1", forecast_vol=0.10):
    return SignalObservation(ticker=ticker, market_timestamp=ts - pd.Timedelta(seconds=1), evaluation_timestamp=ts, signal=signal, confidence=confidence,
                             forecast_vol=forecast_vol, regime=regime, model_version=model, strategy_version=strategy)


def md(ticker, close, ts):
    bar = Bar(ticker, BarInterval.FIVE_MINUTES, ts, ts, close, close + 1, close - 1, close, 1_000_000.0)
    return MarketDataSlice(bar=bar, quote=Quote(ticker, ts, ts, close, close - 0.1, close + 0.1))


def started_runtime(tmp_path, fault_hook=None, clock=None, **cfg) -> tuple[PaperRuntime, OpsContext]:
    ops = make_ops(tmp_path, clock)
    register_baseline(ops)
    config = RuntimeConfig(risk_limits=limits(), **cfg)
    rt = PaperRuntime(ops, config, fault_hook)
    rt.start()
    return rt, ops


def cycle_inputs(t, signals: dict, prices: dict):
    """signals: ticker -> signal | (signal, regime)"""
    observations = []
    for tk, s in signals.items():
        sig, reg = s if isinstance(s, tuple) else (s, BULL)
        observations.append(obs(tk, sig, t, regime=reg))
    return observations, {tk: md(tk, p, t) for tk, p in prices.items()}


def scenario(days: int = 1):
    """A deterministic 6-cycle-per-day paper scenario over SPY (long) and TLT (short): debounce, entries, mark, two exits, quiet cycle."""
    out = []
    for d in range(days):
        base = T0 + pd.Timedelta(days=d)
        out.append((base, {"SPY": 0.6, "TLT": -0.5}, {"SPY": 500.0 + d, "TLT": 90.0}))
        out.append((base + pd.Timedelta(minutes=5), {"SPY": 0.6, "TLT": -0.5}, {"SPY": 500.0 + d, "TLT": 90.0}))
        out.append((base + pd.Timedelta(minutes=10), {"SPY": 0.6, "TLT": -0.5}, {"SPY": 505.0 + d, "TLT": 89.0}))
        out.append((base + pd.Timedelta(hours=2), {"SPY": (0.6, BEAR), "TLT": -0.5}, {"SPY": 510.0 + d, "TLT": 88.0}))
        out.append((base + pd.Timedelta(hours=2, minutes=5), {"SPY": 0.0, "TLT": (-0.5, BEAR)}, {"SPY": 510.0 + d, "TLT": 87.0}))
        out.append((base + pd.Timedelta(hours=2, minutes=10), {}, {"SPY": 510.0 + d, "TLT": 87.0}))
    return out


def drive(rt, cycles):
    outs = []
    for t, signals, prices in cycles:
        o, m = cycle_inputs(t, signals, prices)
        outs.append(rt.run_cycle(o, m, t))
    return outs


def new_runtime(ops, fault_hook=None, **cfg) -> PaperRuntime:
    return PaperRuntime(ops, RuntimeConfig(risk_limits=limits(), **cfg), fault_hook)


def store_rows(ops, name):
    import pandas as pd_
    p = ops.paper_dir / "stores" / name
    return pd_.read_csv(p) if p.exists() else pd_.DataFrame()


def performance_payload(ops, date="2024-06-10", initial_equity=100_000.0):
    """The Phase 7 performance payload computed from the paper runtime's persisted stores (no fabricated numbers)."""
    from apex.performance.base44_sync import build_performance_payload
    from apex.performance.engine import PerformanceEngine, load_inputs
    s = ops.paper_dir / "stores"
    inputs = load_inputs(s / "portfolio_states.csv", s / "position_snapshots.csv", s / "trade_ledger.csv", s / "closed_trades.csv", initial_equity=initial_equity, portfolio_id="apex-intraday-v1")
    return build_performance_payload(PerformanceEngine().evaluate(inputs), date), PerformanceEngine().evaluate(inputs)
