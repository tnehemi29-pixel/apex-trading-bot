"""Shared builders for Phase 7 tests: the golden fixture as mutable
DataFrames, a low-threshold config, and small synthetic frame makers."""

import copy
import json
from pathlib import Path

import pandas as pd

from apex.performance.common import MetricConfig, PerformanceConfig
from apex.performance.engine import PerformanceEngine, PerformanceInputs

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "golden_portfolio.json").read_text())

LOW_CFG = PerformanceConfig(
    metrics=MetricConfig(min_obs_volatility=5, min_obs_risk_adjusted=5, min_obs_annualized=5, min_obs_beta=5, min_trades_distribution=3, min_trades_bootstrap=3),
    bootstrap_resamples=200,
)


def golden_frames() -> dict:
    g = copy.deepcopy(GOLDEN)
    return {
        "portfolio_states": pd.DataFrame(g["portfolio_states"]), "position_snapshots": pd.DataFrame(g["position_snapshots"]),
        "trade_ledger": pd.DataFrame(g["trade_ledger"]), "closed_trades": pd.DataFrame(g["closed_trades"]),
    }


def golden_closes() -> pd.Series:
    s = pd.Series(GOLDEN["benchmark_spy_closes"])
    s.index = pd.to_datetime(s.index)
    return s


def evaluate(frames: dict, config: PerformanceConfig = LOW_CFG, benchmark: bool = True, as_of=None, **kw):
    inputs = PerformanceInputs(**frames, benchmark_closes={"SPY": golden_closes()} if benchmark else {}, initial_equity=GOLDEN["initial_cash"], **kw)
    return PerformanceEngine(config).evaluate(inputs, as_of=as_of)


def codes(result, severity=None) -> set:
    return {i.code for i in result.issues if severity is None or i.severity == severity}


def daily_states(equities, start="2024-06-10", initial=100_000.0, tz_hour="20:00:00+00:00", portfolio_id="p"):
    """Portfolio-state frame with one snapshot per business day and the given end-of-day equities."""
    dates = pd.bdate_range(start, periods=len(equities))
    rows = []
    for d, e in zip(dates, equities):
        rows.append(dict(portfolio_id=portfolio_id, timestamp=f"{d.date()}T{tz_hour}", market_timestamp=f"{d.date()}T19:55:00+00:00", cash=e, gross_exposure=0.0,
                         net_exposure=0.0, equity=e, unrealized_pnl=0.0, realized_pnl=e - initial, total_pnl=e - initial, open_position_count=0,
                         etf_exposure=0.0, options_exposure=0.0, long_exposure=0.0, short_exposure=0.0))
    return pd.DataFrame(rows)
