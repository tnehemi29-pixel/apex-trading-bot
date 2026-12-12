"""Module 10 — Statistical validation. A gate, not garnish (Volume II): a
strategy doesn't get reported as "working" on backtest performance alone.

Two checks implemented here:

  - `block_bootstrap_metric`: resamples the strategy's *own* return series in
    contiguous blocks (respecting its autocorrelation) to get a confidence
    interval on a metric, e.g. Sharpe. Answers "how uncertain is this number
    given the amount of data we have?"

  - `permutation_test`: circularly shifts the *position* series by a random
    offset, keeping every property of the position sequence (its values,
    autocorrelation, how often it trades) but breaking its specific temporal
    alignment with the realized returns. Recomputes the metric under many
    random shifts to build a null distribution, then asks "is our specific
    timing better than a random alignment of a signal with the same
    statistical properties, or could this Sharpe have happened by chance
    positioning?" This is what actually tests forecasting skill, as opposed
    to just the existence of a positive number.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from apex.research.backtest import net_strategy_returns


@dataclass
class BootstrapResult:
    point_estimate: float
    lower: float
    upper: float
    ci: float
    n_bootstrap: int
    excludes_zero: bool  # True if the whole CI is on one side of zero


@dataclass
class PermutationResult:
    observed_metric: float
    null_mean: float
    null_std: float
    p_value: float  # P(null metric >= observed), one-sided
    n_permutations: int


def block_bootstrap_metric(
    returns: pd.Series,
    metric_fn: Callable[[pd.Series], float],
    n_bootstrap: int = 1000,
    block_size: int = 20,
    ci: float = 0.90,
    random_state: int = 0,
) -> BootstrapResult:
    rng = np.random.default_rng(random_state)
    values = returns.to_numpy()
    n = len(values)
    n_blocks = max(1, n // block_size)

    point_estimate = metric_fn(returns)

    samples = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        block_starts = rng.integers(0, max(1, n - block_size), size=n_blocks)
        resampled = np.concatenate([values[s : s + block_size] for s in block_starts])
        samples[b] = metric_fn(pd.Series(resampled))

    alpha = (1 - ci) / 2
    lower = float(np.nanpercentile(samples, 100 * alpha))
    upper = float(np.nanpercentile(samples, 100 * (1 - alpha)))

    return BootstrapResult(
        point_estimate=point_estimate,
        lower=lower,
        upper=upper,
        ci=ci,
        n_bootstrap=n_bootstrap,
        excludes_zero=(lower > 0) or (upper < 0),
    )


def permutation_test(
    positions: pd.Series,
    asset_return: pd.Series,
    cost_bps: float,
    metric_fn: Callable[[pd.Series], float],
    n_permutations: int = 1000,
    random_state: int = 0,
    min_shift: int = 20,
) -> PermutationResult:
    """`min_shift` keeps random circular shifts far enough from zero that a
    permutation isn't ~identical to the real alignment by chance.
    """
    observed_returns = net_strategy_returns(positions, asset_return, cost_bps)
    observed_metric = metric_fn(observed_returns.fillna(0))

    rng = np.random.default_rng(random_state)
    n = len(positions)
    pos_values = positions.to_numpy()

    null_metrics = np.empty(n_permutations)
    possible_shifts = [s for s in range(min_shift, n - min_shift) if s != 0]
    for i in range(n_permutations):
        shift = rng.choice(possible_shifts)
        shifted_positions = pd.Series(np.roll(pos_values, shift), index=positions.index)
        shifted_returns = net_strategy_returns(shifted_positions, asset_return, cost_bps)
        null_metrics[i] = metric_fn(shifted_returns.fillna(0))

    p_value = float((1 + np.sum(null_metrics >= observed_metric)) / (1 + n_permutations))

    return PermutationResult(
        observed_metric=observed_metric,
        null_mean=float(np.mean(null_metrics)),
        null_std=float(np.std(null_metrics)),
        p_value=p_value,
        n_permutations=n_permutations,
    )
