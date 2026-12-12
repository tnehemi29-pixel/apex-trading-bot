"""Hidden Markov Model regime detection (Module 3B): fit 2-6 states, select by
BIC, and report agreement against the simple threshold-based classifier as a
sanity check.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import linear_sum_assignment

DEFAULT_STATE_RANGE = range(2, 7)


def fit_best_hmm(X: np.ndarray, state_range=DEFAULT_STATE_RANGE, random_state: int = 0):
    """Fit a GaussianHMM for each n_states in state_range, pick the lowest BIC.

    BIC = -2 * log_likelihood + n_params * log(n_samples), where n_params
    counts transition probabilities, means, and (full) covariances.
    """
    n_samples, n_features = X.shape
    bic_by_n: dict[int, float] = {}
    best_model = None
    best_bic = np.inf

    for n_states in state_range:
        model = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=200, random_state=random_state)
        model.fit(X)
        log_likelihood = model.score(X)

        n_params = (
            n_states * (n_states - 1)  # transition matrix (rows sum to 1)
            + n_states - 1  # initial state distribution
            + n_states * n_features  # means
            + n_states * n_features * (n_features + 1) / 2  # full covariances
        )
        bic = -2 * log_likelihood + n_params * np.log(n_samples)
        bic_by_n[n_states] = bic

        if bic < best_bic:
            best_bic = bic
            best_model = model

    assert best_model is not None
    return best_model, bic_by_n


def hmm_state_sequence(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


def align_labels(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Remap `candidate`'s integer labels onto `reference`'s label space to
    maximize overlap (labels from independent clustering/HMM fits are
    arbitrary permutations of each other, so raw equality is meaningless
    without this alignment step).
    """
    ref_states = np.unique(reference)
    cand_states = np.unique(candidate)
    n = max(len(ref_states), len(cand_states))

    cost = np.zeros((n, n))
    for i, r in enumerate(ref_states):
        for j, c in enumerate(cand_states):
            cost[i, j] = -np.sum((reference == r) & (candidate == c))

    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {cand_states[j]: ref_states[i] for i, j in zip(row_ind, col_ind) if j < len(cand_states)}
    return np.array([mapping.get(c, c) for c in candidate])


def agreement_rate(reference: np.ndarray, candidate: np.ndarray) -> float:
    aligned = align_labels(reference, candidate)
    return float(np.mean(aligned == reference))
