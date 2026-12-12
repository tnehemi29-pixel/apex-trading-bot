import numpy as np
import pandas as pd

from apex.research.metrics import sharpe_ratio
from apex.research.validation import block_bootstrap_metric, permutation_test


def test_block_bootstrap_ci_excludes_zero_for_strong_positive_signal():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.002, 0.005, 500))  # strong, consistent positive drift
    result = block_bootstrap_metric(returns, sharpe_ratio, n_bootstrap=200, block_size=20)
    assert result.point_estimate > 0
    assert result.excludes_zero
    assert result.lower < result.upper


def test_block_bootstrap_ci_does_not_reliably_exclude_zero_for_noise():
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.0, 0.01, 500))  # pure noise, zero mean
    result = block_bootstrap_metric(returns, sharpe_ratio, n_bootstrap=200, block_size=20, ci=0.90)
    assert result.lower < 0 < result.upper  # CI should span zero for a null signal


def test_permutation_test_detects_perfect_foresight_as_significant():
    rng = np.random.default_rng(2)
    n = 600
    asset_return = pd.Series(rng.normal(0.0003, 0.01, n), index=pd.bdate_range("2018-01-01", periods=n))
    # perfect foresight: position today equals the SIGN of tomorrow's return -> maximal genuine skill
    positions = np.sign(asset_return.shift(-1)).fillna(0)

    result = permutation_test(positions, asset_return, cost_bps=0.0, metric_fn=sharpe_ratio, n_permutations=200, random_state=0)
    assert result.p_value < 0.05  # should be far out in the tail of the null


def test_permutation_test_is_calibrated_for_unrelated_noise_positions():
    """A p-value < 0.05 happens ~5% of the time by chance even when positions
    are genuinely unrelated to returns -- that's the definition of a p-value,
    not a bug. So check calibration across many independent draws (p-values
    should be roughly uniform on [0,1], i.e. not systematically tiny) rather
    than asserting on a single draw, which would be flaky by construction.
    """
    p_values = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 300
        asset_return = pd.Series(rng.normal(0.0003, 0.01, n), index=pd.bdate_range("2018-01-01", periods=n))
        unrelated_positions = pd.Series(rng.choice([-1.0, 0.0, 1.0], size=n), index=asset_return.index)
        result = permutation_test(
            unrelated_positions, asset_return, cost_bps=0.0, metric_fn=sharpe_ratio, n_permutations=100, random_state=seed
        )
        p_values.append(result.p_value)

    mean_p = np.mean(p_values)
    frac_significant = np.mean(np.array(p_values) < 0.05)
    assert 0.3 < mean_p < 0.7  # roughly uniform, not systematically near 0 or 1
    assert frac_significant < 0.35  # not wildly more than the ~5% false-positive rate a real null would give


def test_permutation_result_fields_well_formed():
    rng = np.random.default_rng(4)
    n = 400
    asset_return = pd.Series(rng.normal(0.0, 0.01, n), index=pd.bdate_range("2019-01-01", periods=n))
    positions = pd.Series(rng.uniform(-1, 1, n), index=asset_return.index)
    result = permutation_test(positions, asset_return, cost_bps=5.0, metric_fn=sharpe_ratio, n_permutations=100, random_state=5)
    assert 0.0 <= result.p_value <= 1.0
    assert result.null_std >= 0
