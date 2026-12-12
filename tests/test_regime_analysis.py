import numpy as np
import pandas as pd

from apex.research.regime_analysis import evaluate_by_regime


def test_skipped_when_too_few_days_in_regime():
    idx = pd.bdate_range("2020-01-01", periods=200)
    positions = pd.Series(0.5, index=idx)
    asset_return = pd.Series(0.001, index=idx)
    regime_labels = pd.Series(["rare"] * 50 + ["common"] * 150, index=idx)

    out = evaluate_by_regime(positions, asset_return, regime_labels, min_days_to_test=100)
    assert out["rare"].skipped
    assert not out["common"].skipped


def test_detects_skill_confined_to_one_regime():
    """Construct positions with genuine forward-looking skill ONLY during
    'skilled' regime days, and pure noise during 'noisy' regime days -- the
    per-regime split should surface the difference that a pooled test would
    average away.
    """
    rng = np.random.default_rng(0)
    n = 600
    idx = pd.bdate_range("2015-01-01", periods=n)

    asset_return = pd.Series(rng.normal(0.0, 0.01, n), index=idx)
    regime_labels = pd.Series(np.where(np.arange(n) % 2 == 0, "skilled", "noisy"), index=idx)

    positions = pd.Series(0.0, index=idx)

    # skilled regime: position at each occurrence correctly anticipates the
    # return at the NEXT occurrence of this same regime -- matching how
    # evaluate_by_regime pairs shift(1) within the regime-filtered subset
    # (previous occurrence of the regime, not previous calendar day).
    skilled_mask = regime_labels == "skilled"
    skilled_dates = idx[skilled_mask]
    skilled_returns = asset_return.loc[skilled_dates]
    positions.loc[skilled_dates] = np.sign(skilled_returns.shift(-1)).fillna(0) * 0.8

    # noisy regime: random, unrelated position
    noisy_mask = regime_labels == "noisy"
    positions[noisy_mask] = rng.choice([-0.5, 0.0, 0.5], size=noisy_mask.sum())

    out = evaluate_by_regime(
        positions, asset_return, regime_labels,
        cost_bps=0.0, min_periods=20, min_days_to_test=100, n_bootstrap=100, n_permutations=100, random_state=1,
    )

    assert out["skilled"].permutation.p_value < 0.05
    assert out["noisy"].permutation.p_value > 0.05
