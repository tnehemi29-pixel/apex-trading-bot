import numpy as np
import pytest

from apex.regime.hmm_model import agreement_rate, align_labels
from apex.regime.pipeline import run_regime_detection


def test_align_labels_recovers_permutation():
    reference = np.array([0, 0, 1, 1, 2, 2] * 10)
    # candidate uses a different label space but same grouping: 0->5, 1->7, 2->9
    permuted = np.where(reference == 0, 5, np.where(reference == 1, 7, 9))
    aligned = align_labels(reference, permuted)
    assert np.array_equal(aligned, reference)


def test_agreement_rate_is_one_for_relabeled_identical_partition():
    reference = np.array([0, 1, 0, 1, 0, 1] * 10)
    permuted = np.where(reference == 0, 9, 4)
    assert agreement_rate(reference, permuted) == pytest.approx(1.0)


def test_agreement_rate_is_low_for_unrelated_partitions():
    rng = np.random.default_rng(0)
    reference = rng.integers(0, 2, 200)
    unrelated = rng.integers(0, 2, 200)
    rate = agreement_rate(reference, unrelated)
    assert 0.3 < rate < 0.7  # roughly chance level, not suspiciously high or low


@pytest.mark.slow
def test_full_pipeline_runs_end_to_end(two_regime_ohlcv):
    result = run_regime_detection(two_regime_ohlcv["close"], stride=20, random_state=0)

    assert isinstance(result.current_regime, str)
    assert 1 / 3 - 1e-9 <= result.agreement <= 1.0 + 1e-9
    assert set(result.votes.keys()) == {"markov_chain", "hmm", "clustering"}

    assert list(result.legacy_transition_matrix.index) == list(result.legacy_transition_matrix.columns)
    assert list(result.stride_transition_matrix.index) == list(result.stride_transition_matrix.columns)
    assert result.stride_transition_matrix.shape[0] >= 2

    row_sums = result.stride_transition_matrix.sum(axis=1)
    for total in row_sums:
        assert total == pytest.approx(1.0) or total == pytest.approx(0.0)

    assert 2 <= result.hmm_n_states <= 6
    assert 2 <= result.gmm_n_states <= 6
    assert 0.0 <= result.hmm_vs_threshold_agreement <= 1.0
