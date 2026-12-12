"""Module 9 — Expanding walk-forward backtest.

Convention, stated explicitly for auditability (Volume I: "every reported
performance figure must state the assumptions under which it was obtained"):
  - position[t] is the target position established using only information
    available up to and including close[t] (today's model output).
  - strategy_return[t] = position[t-1] * asset_return[t] — yesterday's
    established position earns today's return. Today's own return is NOT
    available to today's decision (no look-ahead).
  - transaction cost is charged in the same period the position changes,
    ahead of that position having earned anything — a conservative
    (performance-understating, not overstating) timing convention.

This backtests signal quality (Module 4/5 ensemble) with a pluggable Module 6
position-sizing function — Module 7's full portfolio optimizer (multi-asset
allocation) is still not wired in; this is single-asset only.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from apex.ensemble.aggregation import EnsembleModel
from apex.models.linear_alpha import InsufficientTrainingDataError
from apex.portfolio.sizing import SizingContext, confidence_scaled_sizing
from apex.research import metrics as m


def net_strategy_returns(positions: pd.Series, asset_return: pd.Series, cost_bps: float) -> pd.Series:
    """Shared formula: position[t-1] earns asset_return[t], minus turnover
    cost charged when position[t] differs from position[t-1]. Used by both
    the backtest engine and the permutation test in `validation.py` so the
    null distribution is computed under the exact same accounting.
    """
    turnover = positions.diff().abs()
    cost = turnover * (cost_bps / 10_000)
    return positions.shift(1) * asset_return - cost


@dataclass
class BacktestResult:
    positions: pd.Series
    strategy_returns: pd.Series  # net of costs, out-of-sample window only
    benchmark_returns: pd.Series  # buy-and-hold, same window
    strategy_metrics: dict
    benchmark_metrics: dict
    contributions: pd.DataFrame  # per-model expected_return over the OOS window
    weights_history: list[dict] = field(default_factory=list)
    refit_count: int = 0
    skipped_refits: int = 0


def walk_forward_backtest(
    close: pd.Series,
    features: pd.DataFrame,
    model_factory: Callable[[], EnsembleModel],
    min_train_periods: int = 756,  # ~3 trading years
    retrain_every: int = 21,  # ~monthly
    cost_bps: float = 5.0,  # one-way cost per unit of turnover, in basis points
    periods_per_year: int = 252,
    position_sizing_fn: Callable[[SizingContext], float] = confidence_scaled_sizing,
) -> BacktestResult:
    if min_train_periods >= len(close) - 10:
        raise ValueError(
            f"min_train_periods={min_train_periods} leaves too little data out of {len(close)} rows for a meaningful walk-forward window"
        )

    n = len(close)
    positions = pd.Series(0.0, index=close.index)
    contributions: dict[str, list] = {}
    weights_history: list[dict] = []
    refit_count = 0
    skipped_refits = 0

    current_model: EnsembleModel | None = None

    for t in range(min_train_periods, n):
        should_refit = current_model is None or (t - min_train_periods) % retrain_every == 0
        if should_refit:
            train_close = close.iloc[:t]  # strictly before today: expanding window
            train_features = features.iloc[:t]
            candidate = model_factory()
            try:
                candidate.fit(train_features, train_close)
                current_model = candidate
                refit_count += 1
                weights_history.append({"date": close.index[t], **current_model.weights})
            except InsufficientTrainingDataError:
                skipped_refits += 1
                # keep using the previous model (or stay flat if there isn't one yet)

        if current_model is None:
            continue

        predict_close = close.iloc[: t + 1]  # includes today — today's info is available for today's decision
        predict_features = features.iloc[: t + 1]
        output = current_model.predict(predict_features, predict_close)

        today_return = output.expected_return.iloc[-1]
        today_confidence = output.confidence.iloc[-1]
        today_vol = output.expected_volatility.iloc[-1]
        if pd.isna(today_return) or pd.isna(today_confidence):
            continue

        ctx = SizingContext(expected_return=today_return, confidence=today_confidence, forecast_vol=today_vol)
        position = position_sizing_fn(ctx)
        if pd.isna(position):
            continue
        positions.iloc[t] = position

        for name, series in output.contributions.items():
            contributions.setdefault(name, []).append((close.index[t], series.iloc[-1]))

    oos_start_idx = min_train_periods
    oos_index = close.index[oos_start_idx:]

    asset_return = close.pct_change()
    strategy_return_full = net_strategy_returns(positions, asset_return, cost_bps)
    strategy_returns = strategy_return_full.loc[oos_index].fillna(0)

    benchmark_returns = asset_return.loc[oos_index].fillna(0)

    contributions_df = pd.DataFrame(
        {name: pd.Series(dict(pairs)) for name, pairs in contributions.items()}
    ).reindex(oos_index)

    return BacktestResult(
        positions=positions.loc[oos_index],
        strategy_returns=strategy_returns,
        benchmark_returns=benchmark_returns,
        strategy_metrics=m.summarize(strategy_returns, periods_per_year),
        benchmark_metrics=m.summarize(benchmark_returns, periods_per_year),
        contributions=contributions_df,
        weights_history=weights_history,
        refit_count=refit_count,
        skipped_refits=skipped_refits,
    )
