"""Module 6 — Position sizing.

Two strategies, so the backtest engine can A/B them honestly rather than
silently swapping one for the other:

  - `confidence_scaled_sizing`: the naive Phase 2 approach (position magnitude
    = statistical confidence). Diagnosed as the cause of chronic
    under-investment: a well-calibrated but modest edge always has small
    confidence under this metric, which shrinks position size toward zero
    even when the direction is worth acting on.
  - `volatility_target_sizing`: what Volume II Module 6 actually specifies —
    `position = direction * target_vol / forecast_vol`, leverage-capped.
    Confidence is used only as a minimum-bar gate (take no position at all
    below the threshold), not as a continuous size multiplier — risk is
    already priced in via forecast_vol, so multiplying by confidence on top
    of that double-penalizes the same uncertainty.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SizingContext:
    expected_return: float
    confidence: float
    forecast_vol: float


def confidence_scaled_sizing(ctx: SizingContext, max_position: float = 1.0) -> float:
    if np.isnan(ctx.expected_return) or np.isnan(ctx.confidence):
        return float("nan")
    return float(np.clip(np.sign(ctx.expected_return) * ctx.confidence, -max_position, max_position))


def volatility_target_sizing(
    ctx: SizingContext,
    target_annual_vol: float = 0.10,
    max_leverage: float = 1.0,
    min_confidence: float = 0.05,
) -> float:
    if np.isnan(ctx.expected_return) or np.isnan(ctx.confidence) or np.isnan(ctx.forecast_vol) or ctx.forecast_vol <= 0:
        return float("nan")
    if ctx.confidence < min_confidence:
        return 0.0
    direction = np.sign(ctx.expected_return)
    raw_position = direction * (target_annual_vol / ctx.forecast_vol)
    return float(np.clip(raw_position, -max_leverage, max_leverage))


def demean_positions_causal(positions: pd.Series, min_periods: int = 60) -> pd.Series:
    """Strip out a strategy's average net exposure to isolate pure timing
    skill from a structural long/short bias (Volume III's own logic: a
    persistent tilt in a trending asset can produce a positive Sharpe with
    zero real timing skill -- this is the direct test of that).

    Uses each day's *expanding* mean (only positions up to and including that
    day), never a single mean computed over the whole window, so nothing here
    uses future information -- day t's neutral position depends only on
    positions[0..t]. Before `min_periods` days of history, there isn't enough
    data to know the strategy's own average bias yet, so the position is held
    flat (0) rather than guessing.
    """
    expanding_mean = positions.expanding(min_periods=min_periods).mean()
    neutral = positions - expanding_mean
    return neutral.where(expanding_mean.notna(), 0.0)
