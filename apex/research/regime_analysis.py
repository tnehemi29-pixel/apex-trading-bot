"""Regime-filtered timing test: the pooled market-neutral result showed no
genuine timing skill overall. This tests the more specific hypothesis that
skill might exist *within* a particular regime and get diluted when averaged
across all of them (Volume IV, "regime-aware models": different regimes may
favor different models).

Convention, stated explicitly: within each regime, positions/returns are
treated as their own time-ordered sub-series (i.e. `shift(1)` means "the
previous occurrence of this regime", not "the previous calendar day"). That's
the right question to ask here -- "does yesterday's-in-this-regime signal
predict today's-in-this-regime return" -- but it is a different, weaker
notion of causality than the calendar-day backtest, since real trading can't
skip straight from one non-contiguous regime day to the next. This is a
research diagnostic, not a deployable regime-conditional strategy.

Uses the cheap, fully causal, already-tested `threshold_regime` classifier
from Phase 1 (Module 3's rule-based baseline) rather than refitting the full
HMM/GMM consensus at every walk-forward step, which would be substantially
more expensive for what is, here, a diagnostic test of a hypothesis rather
than a production regime engine.
"""

from dataclasses import dataclass

import pandas as pd

from apex.portfolio.sizing import demean_positions_causal
from apex.research.backtest import net_strategy_returns
from apex.research.metrics import sharpe_ratio
from apex.research.validation import BootstrapResult, PermutationResult, block_bootstrap_metric, permutation_test


@dataclass
class RegimeEvaluation:
    regime: str
    n_days: int
    skipped: bool
    sharpe: float | None = None
    bootstrap: BootstrapResult | None = None
    permutation: PermutationResult | None = None


def evaluate_by_regime(
    positions: pd.Series,
    asset_return: pd.Series,
    regime_labels: pd.Series,
    cost_bps: float = 5.0,
    min_periods: int = 40,
    min_days_to_test: int = 100,
    n_bootstrap: int = 500,
    n_permutations: int = 500,
    random_state: int = 0,
) -> dict[str, RegimeEvaluation]:
    common_index = positions.index.intersection(regime_labels.index)
    results: dict[str, RegimeEvaluation] = {}

    for regime in sorted(regime_labels.loc[common_index].unique()):
        regime_index = common_index[regime_labels.loc[common_index] == regime]
        n_days = len(regime_index)

        if n_days < min_days_to_test:
            results[regime] = RegimeEvaluation(regime=regime, n_days=n_days, skipped=True)
            continue

        sub_positions = positions.loc[regime_index]
        sub_asset_return = asset_return.loc[regime_index]

        neutral_positions = demean_positions_causal(sub_positions, min_periods=min_periods)
        neutral_returns = net_strategy_returns(neutral_positions, sub_asset_return, cost_bps).fillna(0)

        sharpe = sharpe_ratio(neutral_returns)
        boot = block_bootstrap_metric(neutral_returns, sharpe_ratio, n_bootstrap=n_bootstrap, block_size=10, random_state=random_state)
        min_shift = max(5, n_days // 6)
        perm = permutation_test(
            neutral_positions, sub_asset_return, cost_bps, sharpe_ratio,
            n_permutations=n_permutations, random_state=random_state, min_shift=min_shift,
        )

        results[regime] = RegimeEvaluation(
            regime=regime, n_days=n_days, skipped=False, sharpe=sharpe, bootstrap=boot, permutation=perm
        )

    return results
