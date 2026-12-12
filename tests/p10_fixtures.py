"""Phase 10 fixtures: an OpsContext with a deterministic clock and clean repo state, the real V1 baseline, a labeled SIMULATED market, and small helpers
that drive the REAL system loop (validated feed -> frozen-V1 signals -> paper runtime -> daily close)."""

import pandas as pd

from apex.ops.harness import make_system
from apex.ops.simulation import SCENARIO_SEGMENTS, SimulatedSource, SyntheticMarket, UNIVERSE
from apex.ops.system import regular_session_plan
from tests.ops_fixtures import make_ops, register_baseline

TRADING_SEGMENTS = SCENARIO_SEGMENTS


SEED = 1  # fixture selection for coverage (7 of 8 assets trade in the scenario); chosen by asset count only, never by P&L


def make_env(tmp_path, sessions=6, segments=TRADING_SEGMENTS, tickers=UNIVERSE, clean=True, env=None, baseline=True, seed=SEED, **market_kw):
    ops = make_ops(tmp_path, clean=clean, env=env)
    if baseline:
        register_baseline(ops)
    market = SyntheticMarket(seed=seed, sessions=sessions, segments=segments, tickers=tickers, **market_kw)
    return ops, market


def new_system(ops, market, source=None, **kw):
    return make_system(ops, market, source or SimulatedSource(market), **kw)


def plan(market, i=0):
    return regular_session_plan(market.dates[i], market.interval)


def run_sessions(system, market, n=None, start=0):
    return [system.run_session(plan(market, i)) for i in range(start, n if n is not None else len(market.dates))]


def cycle_time(market, session=0, k=3):
    return plan(market, session).cycle_times[k]


def stores(ops, name):
    p = ops.paper_dir / "stores" / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


__all__ = ["make_env", "new_system", "plan", "run_sessions", "cycle_time", "stores", "SimulatedSource", "SyntheticMarket", "UNIVERSE", "TRADING_SEGMENTS"]
