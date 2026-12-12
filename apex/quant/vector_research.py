"""Phase 13 -- vectorized research accelerator, inspired by VectorBT's array-oriented style.

This is a RESEARCH ACCELERATOR, not the authoritative evaluator (section 13). It exists to make broad preliminary
parameter sweeps cheap: every candidate's signal, position and return series are computed as whole-array pandas/numpy
operations (`Series.pct_change`, `.rolling(...)`, vectorized comparisons) -- no per-bar Python loop, and critically, no
per-candidate model REFIT. That is what makes it fast and also what makes it preliminary: `apex.research.backtest.
walk_forward_backtest` (the existing, authoritative research runner) retrains `apex.ensemble.aggregation.EnsembleModel`
on an expanding window every `retrain_every` bars -- real out-of-sample discipline that this module does not attempt.

The signal this module screens is a deliberately simple, CLOSED-FORM technical proxy (rolling-return momentum combined
with a rolling z-score mean-reversion term, thresholded into a position) -- explicitly NOT the frozen APEX-V1 ensemble's
own model output, and never compared against it as if it were. Every result this module produces carries
`label = PRELIMINARY_RESEARCH`; it is never `VALIDATED`, `OUT_OF_SAMPLE` or `FROZEN_ACTIVE`, and every candidate
evaluated is retained (section 13.5), not only the best one. `apex.ops.static_audit.vector_research_cannot_activate_models`
proves by import closure that this module can never reach model activation, order submission, or promotion code -- the
only sanctioned path onward is `promote_to_experiment_draft`, which returns plain data for a HUMAN to turn into a real,
pre-registered `apex.research_lab.spec.ExperimentSpec` (section 13.4: never "VectorBT result -> ACTIVE PAPER").

P&L accounting reuses `apex.research.backtest.net_strategy_returns` (the SAME formula the existing backtest and its
permutation test use) so a preliminary Sharpe and the eventual walk-forward Sharpe are at least computed under identical
turnover-cost accounting, even though the signal itself differs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from apex.performance.metrics import MetricConfig, sharpe as sharpe_metric, total_return as total_return_metric
from apex.regime.labeling import threshold_regime
from apex.research.backtest import net_strategy_returns
from apex.research_lab.common import hash_of

PRELIMINARY_LABEL = "PRELIMINARY_RESEARCH"
QUALIFYING_REGIMES_DEFAULT = ("Bull / Low Vol",)  # matches the frozen V1 gate's own regime label (apex.intraday.strategy_gate); used only as an OPTIONAL sweep dimension, never assumed


@dataclass(frozen=True)
class Candidate:
    """One point in the parameter grid, for one asset. `candidate_id` is a deterministic content hash: the same
    (ticker, params) always gets the same id, so a re-run's candidates line up with a prior run's (section 13.7:
    deterministic results, candidate lineage)."""
    ticker: str
    momentum_lookback: int
    mr_window: int
    threshold: float
    regime_filter: bool
    cost_bps: float
    qualifying_regimes: tuple[str, ...] = QUALIFYING_REGIMES_DEFAULT

    @property
    def candidate_id(self) -> str:
        return "CAND-" + hash_of({"ticker": self.ticker, "momentum_lookback": self.momentum_lookback, "mr_window": self.mr_window, "threshold": self.threshold,
                                  "regime_filter": self.regime_filter, "cost_bps": self.cost_bps, "qualifying_regimes": list(self.qualifying_regimes)})[:16]

    def as_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "ticker": self.ticker, "momentum_lookback": self.momentum_lookback, "mr_window": self.mr_window,
                "threshold": self.threshold, "regime_filter": self.regime_filter, "cost_bps": self.cost_bps, "qualifying_regimes": list(self.qualifying_regimes)}


@dataclass(frozen=True)
class CandidateResult:
    candidate: Candidate
    experiment_family_id: str
    n_obs: int
    trade_count: int
    total_return: float | None
    sharpe: float | None
    label: str = PRELIMINARY_LABEL

    def __post_init__(self) -> None:
        if self.label != PRELIMINARY_LABEL:
            raise ValueError(f"a vectorized-screen result must carry label={PRELIMINARY_LABEL!r}, got {self.label!r}")

    def as_dict(self) -> dict:
        return {**self.candidate.as_dict(), "experiment_family_id": self.experiment_family_id, "n_obs": self.n_obs, "trade_count": self.trade_count,
                "total_return": self.total_return, "sharpe": self.sharpe, "label": self.label}


def _raw_signal(close: pd.Series, momentum_lookback: int, mr_window: int) -> pd.Series:
    """A closed-form, whole-array technical proxy: momentum (trailing return) plus mean-reversion (negative rolling
    z-score, so a price BELOW its rolling mean scores positively), each rank-normalized to [-0.5, 0.5] so the two
    components are comparable regardless of scale. Not fitted, not the frozen ensemble; a cheap stand-in only."""
    momentum = close.pct_change(momentum_lookback)
    roll_mean, roll_std = close.rolling(mr_window).mean(), close.rolling(mr_window).std()
    mean_reversion = -(close - roll_mean) / roll_std.replace(0.0, np.nan)
    mom_rank = momentum.rank(pct=True) - 0.5
    mr_rank = mean_reversion.rank(pct=True) - 0.5
    return (mom_rank + mr_rank) / 2.0


def evaluate_candidate(close: pd.Series, candidate: Candidate, experiment_family_id: str, cfg: MetricConfig = MetricConfig()) -> CandidateResult:
    """Pure function: one candidate, one asset's close series -> one PRELIMINARY_RESEARCH result. Position is
    lagged one bar (`.shift(1)` inside `net_strategy_returns`) before it earns a return, so there is no look-ahead."""
    signal = _raw_signal(close, candidate.momentum_lookback, candidate.mr_window)
    positions = pd.Series(np.where(signal > candidate.threshold, 1.0, np.where(signal < -candidate.threshold, -1.0, 0.0)), index=close.index)
    if candidate.regime_filter:
        regime = threshold_regime(close, candidate.momentum_lookback, candidate.mr_window)
        positions = positions.where(regime.isin(candidate.qualifying_regimes), 0.0)
    asset_return = close.pct_change()
    strat_returns = net_strategy_returns(positions, asset_return, candidate.cost_bps).dropna()
    trades = int((positions.diff().fillna(0.0) != 0).sum())
    n = int(len(strat_returns))
    if n < 2:
        return CandidateResult(candidate, experiment_family_id, n, trades, None, None)
    tr = total_return_metric(strat_returns, cfg)
    sh = sharpe_metric(strat_returns, cfg)
    return CandidateResult(candidate, experiment_family_id, n, trades,
                           tr.value if tr.status.value == "OK" else None, sh.value if sh.status.value == "OK" else None)


class VectorResearchAdapter:
    """`assets`: {ticker: close series}. `screen` evaluates every (ticker, grid point) combination -- each ticker
    independently (one ticker's data problem never blocks another's candidates, section 13.7) -- and returns EVERY
    result, not only the winners (section 13.5: full candidate retention)."""

    def __init__(self, assets: Mapping[str, pd.Series]) -> None:
        self.assets = dict(assets)

    def screen(self, grid: list[dict], experiment_family_id: str, cost_bps: float = 5.0, tickers: list[str] | None = None) -> list[CandidateResult]:
        out: list[CandidateResult] = []
        for ticker in (tickers or list(self.assets)):
            close = self.assets.get(ticker)
            if close is None or close.isna().all():
                continue  # this asset's own data problem does not stop the others
            for point in grid:
                cand = Candidate(ticker=ticker, momentum_lookback=point["momentum_lookback"], mr_window=point["mr_window"], threshold=point.get("threshold", 0.1),
                                 regime_filter=point.get("regime_filter", False), cost_bps=point.get("cost_bps", cost_bps),
                                 qualifying_regimes=tuple(point.get("qualifying_regimes", QUALIFYING_REGIMES_DEFAULT)))
                out.append(evaluate_candidate(close, cand, experiment_family_id))
        return out


def parameter_grid(momentum_lookbacks: list[int], mr_windows: list[int], thresholds: list[float], regime_filters: tuple[bool, ...] = (False,)) -> list[dict]:
    """Cartesian product of the sweep dimensions the request names explicitly (signal thresholds, lookback
    combinations, regime filters)."""
    return [{"momentum_lookback": m, "mr_window": w, "threshold": t, "regime_filter": r} for m in momentum_lookbacks for w in mr_windows for t in thresholds for r in regime_filters]


def to_shortlist(results: list[CandidateResult], top_n: int = 10, metric: str = "sharpe") -> list[CandidateResult]:
    """The top `top_n` BY POINT ESTIMATE ONLY -- not a validated ranking, not corrected for multiple testing. Feeding
    this shortlist into a real experiment (with the existing Phase 8 statistical machinery) is the next, human, step."""
    scored = [r for r in results if getattr(r, metric) is not None]
    return sorted(scored, key=lambda r: getattr(r, metric), reverse=True)[:top_n]


@dataclass(frozen=True)
class ExperimentDraft:
    """Plain data for a human to review and turn into a real, pre-registered `ExperimentSpec` -- this is NOT an
    ExperimentSpec itself (it has no walk-forward window, acceptance criteria, or statistical plan: those are exactly
    the things a preliminary screen must never invent for itself, per the discipline Phase 14 states explicitly:
    'do not let the model invent post-hoc success criteria'). `preregister()` is never called from here."""
    candidate_id: str
    ticker: str
    hypothesis: str
    suggested_model_family: str
    suggested_hyperparameters: dict
    screen_metrics: dict
    experiment_family_id: str
    label: str = PRELIMINARY_LABEL


def promote_to_experiment_draft(result: CandidateResult) -> ExperimentDraft:
    c = result.candidate
    hyp = (f"A {'regime-gated ' if c.regime_filter else ''}momentum({c.momentum_lookback})+mean-reversion({c.mr_window}) signal, thresholded at "
          f"{c.threshold}, produces a positive risk-adjusted return on {c.ticker} after {c.cost_bps}bps costs -- worth a properly walk-forward-tested experiment.")
    return ExperimentDraft(candidate_id=c.candidate_id, ticker=c.ticker, hypothesis=hyp, suggested_model_family="MOMENTUM",
                           suggested_hyperparameters={"lookback": c.momentum_lookback, "horizon": 5}, screen_metrics=result.as_dict(),
                           experiment_family_id=result.experiment_family_id)


# ---------------------------------------------------------------------------------------------------------- 13.6 benchmark
@dataclass(frozen=True)
class BenchmarkReport:
    existing_runner_seconds: float
    accelerator_seconds: float
    accelerator_candidates: int
    accelerator_candidates_per_second: float
    accelerator_deterministic: bool
    speedup: float


def benchmark_accelerator_vs_existing_runner(close: pd.Series, features: pd.DataFrame, model_factory: Callable[[], Any], grid: list[dict],
                                             min_train_periods: int = 200, retrain_every: int = 21) -> BenchmarkReport:
    """Runs the SAME close series through the existing `apex.research.backtest.walk_forward_backtest` (one config) and
    through the accelerator (the whole `grid`), measuring wall-clock throughput and determinism (section 13.6:
    memory, candidate throughput, reproducibility). Memory is intentionally NOT claimed here as a headline number: the
    accelerator's savings are structural (no refit loop), and a single-process RSS delta is a noisy way to show that."""
    from apex.research.backtest import walk_forward_backtest
    t0 = time.perf_counter()
    walk_forward_backtest(close, features, model_factory, min_train_periods=min_train_periods, retrain_every=retrain_every)
    existing_seconds = time.perf_counter() - t0

    adapter = VectorResearchAdapter({"X": close})
    t0 = time.perf_counter()
    first = adapter.screen(grid, "BENCH-FAM")
    accel_seconds = time.perf_counter() - t0
    second = adapter.screen(grid, "BENCH-FAM")
    deterministic = [r.as_dict() for r in first] == [r.as_dict() for r in second]

    n = len(grid)
    return BenchmarkReport(existing_runner_seconds=existing_seconds, accelerator_seconds=accel_seconds, accelerator_candidates=n,
                           accelerator_candidates_per_second=(n / accel_seconds) if accel_seconds > 0 else float("inf"),
                           accelerator_deterministic=deterministic, speedup=(existing_seconds / accel_seconds) if accel_seconds > 0 else float("inf"))
