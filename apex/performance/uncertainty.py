"""Bootstrap confidence intervals (spec section 14).

These are STATISTICAL ESTIMATES of sampling uncertainty under the stated
resampling assumption -- not a prediction, not proof of future
profitability, and they say nothing about model or regime change. The
resampling is deterministic: each interval uses `numpy.random.default_rng(seed)`
with a seed derived from the configured base seed and the metric name, so the
same inputs always give the same interval.

Methods:
  * per-trade metrics (mean trade return, win rate, profit factor):
    i.i.d. percentile bootstrap over closed trades (assumes trades are
    exchangeable; ignores clustering/overlap between trades).
  * daily-series metrics (Sharpe, cumulative return): moving-block
    percentile bootstrap over daily returns with block length
    ceil(n ** (1/3)) to retain some serial dependence; resamples a series of
    the same length as the original.
Sufficiency: at least `min_trades_bootstrap` trades or `min_obs_risk_adjusted`
daily observations; otherwise the result is INSUFFICIENT_DATA with no
interval.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from apex.performance import metrics as m
from apex.performance.common import MetricStatus, PerformanceConfig

LABEL = "Statistical estimate (bootstrap percentile interval). Not proof of future profitability."


@dataclass(frozen=True)
class ConfidenceInterval:
    metric: str
    estimate: float | None
    lower: float | None
    upper: float | None
    confidence: float
    observation_count: int
    n_resamples: int
    seed: int
    method: str
    status: MetricStatus
    note: str = ""
    label: str = LABEL


def derived_seed(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _finish(name, est, samples, n, cfg: PerformanceConfig, method, seed) -> ConfidenceInterval:
    samples = np.asarray([s for s in samples if s is not None and np.isfinite(s)])
    if est is None or len(samples) < max(10, int(0.5 * cfg.bootstrap_resamples)):
        return ConfidenceInterval(name, est, None, None, cfg.bootstrap_confidence, n, cfg.bootstrap_resamples, seed, method,
                                  MetricStatus.UNDEFINED, "statistic undefined in too many resamples")
    alpha = (1 - cfg.bootstrap_confidence) / 2
    lo, hi = np.quantile(samples, [alpha, 1 - alpha])
    return ConfidenceInterval(name, est, float(lo), float(hi), cfg.bootstrap_confidence, n, cfg.bootstrap_resamples, seed, method, MetricStatus.OK)


def _insufficient(name, n, cfg: PerformanceConfig, method, seed, needed) -> ConfidenceInterval:
    return ConfidenceInterval(name, None, None, None, cfg.bootstrap_confidence, n, cfg.bootstrap_resamples, seed, method,
                              MetricStatus.INSUFFICIENT_DATA, f"needs >= {needed} observations, have {n}")


def bootstrap_trades(
    name: str, values: pd.Series, statistic: Callable[[pd.Series], float | None], cfg: PerformanceConfig,
) -> ConfidenceInterval:
    v = values.dropna().reset_index(drop=True)
    n = len(v)
    seed = derived_seed(cfg.bootstrap_seed, name)
    method = "iid percentile bootstrap over closed trades"
    if n < cfg.metrics.min_trades_bootstrap:
        return _insufficient(name, n, cfg, method, seed, cfg.metrics.min_trades_bootstrap)
    est = statistic(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(cfg.bootstrap_resamples, n))
    arr = v.to_numpy()
    samples = [statistic(pd.Series(arr[row])) for row in idx]
    return _finish(name, est, samples, n, cfg, method, seed)


def bootstrap_daily(
    name: str, returns: pd.Series, statistic: Callable[[pd.Series], float | None], cfg: PerformanceConfig,
) -> ConfidenceInterval:
    r = returns.dropna().reset_index(drop=True)
    n = len(r)
    seed = derived_seed(cfg.bootstrap_seed, name)
    block = max(1, math.ceil(n ** (1 / 3))) if n else 1
    method = f"moving-block percentile bootstrap over daily returns (block length {block})"
    if n < cfg.metrics.min_obs_risk_adjusted:
        return _insufficient(name, n, cfg, method, seed, cfg.metrics.min_obs_risk_adjusted)
    est = statistic(r)
    rng = np.random.default_rng(seed)
    arr = r.to_numpy()
    n_blocks = math.ceil(n / block)
    samples = []
    for _ in range(cfg.bootstrap_resamples):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        path = np.concatenate([arr[s:s + block] for s in starts])[:n]
        samples.append(statistic(pd.Series(path)))
    return _finish(name, est, samples, n, cfg, method, seed)


def _mean(s: pd.Series) -> float | None:
    return float(s.mean()) if len(s) else None


def _cum_return(s: pd.Series) -> float | None:
    return float((1 + s).prod() - 1) if len(s) else None


def uncertainty_suite(trade_returns: pd.Series, daily_returns: pd.Series, cfg: PerformanceConfig) -> dict[str, ConfidenceInterval]:
    from apex.research import metrics as rm

    mc = cfg.metrics

    def _sharpe(s: pd.Series) -> float | None:
        v = rm.sharpe_ratio(s, mc.risk_free_rate, mc.periods_per_year)
        return None if np.isnan(v) else float(v)

    return {
        "mean_trade_return": bootstrap_trades("mean_trade_return", trade_returns, _mean, cfg),
        "win_rate": bootstrap_trades("win_rate", trade_returns, m.win_rate_of, cfg),
        "profit_factor": bootstrap_trades("profit_factor", trade_returns, m.profit_factor_of, cfg),
        "sharpe_ratio": bootstrap_daily("sharpe_ratio", daily_returns, _sharpe, cfg),
        "cumulative_return": bootstrap_daily("cumulative_return", daily_returns, _cum_return, cfg),
    }
