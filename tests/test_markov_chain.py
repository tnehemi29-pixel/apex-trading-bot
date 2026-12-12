import numpy as np
import pandas as pd
import pytest

from apex.regime.markov_chain import (
    bootstrap_transition_matrix,
    build_transition_matrix,
    row_entropy_bits,
    stationary_distribution,
)


def test_transition_matrix_rows_sum_to_one_or_zero():
    labels = pd.Series(["A", "A", "B", "A", "B", "B", "A", "B"])
    result = build_transition_matrix(labels, stride=1)
    row_sums = result.matrix.sum(axis=1)
    for total in row_sums:
        assert total == pytest.approx(1.0) or total == pytest.approx(0.0)


def test_deterministic_alternation_is_fully_predictable():
    # A -> B -> A -> B ... : every transition is deterministic, entropy = 0
    labels = pd.Series(["A", "B"] * 50)
    result = build_transition_matrix(labels, stride=1)
    assert result.matrix.loc["A", "B"] == pytest.approx(1.0)
    assert result.matrix.loc["B", "A"] == pytest.approx(1.0)
    assert result.entropy == pytest.approx(0.0, abs=1e-9)


def test_sticky_regime_has_high_self_transition():
    # long runs of A, long runs of B -> P(A->A) and P(B->B) should be high
    rng = np.random.default_rng(0)
    seq = []
    state = "A"
    for _ in range(500):
        seq.append(state)
        if rng.random() < 0.02:  # ~2% chance of switching each step -> sticky
            state = "B" if state == "A" else "A"
    labels = pd.Series(seq)
    result = build_transition_matrix(labels, stride=1)
    assert result.matrix.loc["A", "A"] > 0.9
    assert result.matrix.loc["B", "B"] > 0.9


def test_stride_sampling_uses_non_overlapping_pairs():
    labels = pd.Series(["A", "A", "A", "A", "B", "B", "B", "B", "A", "A", "A", "A"])
    strided = build_transition_matrix(labels, stride=4)
    # pairs are (labels[0],labels[4])=(A,B), (labels[4],labels[8])=(B,A) -> only 2 transitions counted
    assert strided.counts.sum() == 2


def test_stationary_distribution_sums_to_one():
    P = np.array([[0.9, 0.1], [0.3, 0.7]])
    stat = stationary_distribution(P)
    assert stat.sum() == pytest.approx(1.0)
    assert np.all(stat >= 0)


def test_row_entropy_zero_for_deterministic_row():
    P = np.array([[1.0, 0.0], [0.5, 0.5]])
    ent = row_entropy_bits(P)
    assert ent[0] == pytest.approx(0.0)
    assert ent[1] == pytest.approx(1.0)  # max entropy for a fair coin, in bits


def test_bootstrap_ci_bounds_are_ordered_and_valid_probabilities():
    rng = np.random.default_rng(1)
    labels = pd.Series(rng.choice(["A", "B", "C"], size=400, p=[0.6, 0.3, 0.1]))
    lower, upper = bootstrap_transition_matrix(labels, stride=1, n_bootstrap=50, block_size=10)
    assert (lower <= upper + 1e-9).to_numpy().all()
    assert (lower >= -1e-9).to_numpy().all()
    assert (upper <= 1 + 1e-9).to_numpy().all()


def test_legacy_vs_stride_can_differ_on_autocorrelated_labels():
    """Construct a label sequence where the *underlying feature* changes only
    every 20 days but gets relabeled daily (simulating a rolling-window-derived
    regime label) — legacy (stride=1) should show much stickier self-transition
    than a stride=20 sample, since stride=20 samples land near each block
    boundary where transitions are actually happening in this construction.
    """
    block = ["A"] * 20
    other = ["B"] * 20
    labels = pd.Series((block + other) * 10)
    legacy = build_transition_matrix(labels, stride=1)
    strided = build_transition_matrix(labels, stride=20)
    assert legacy.matrix.loc["A", "A"] > strided.matrix.loc["A", "A"]
