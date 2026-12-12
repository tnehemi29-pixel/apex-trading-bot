"""Markov chain transition matrix estimation — the corrected core of Markov 2.0.

Two matrices are always computed side by side:
  - legacy:  every consecutive daily pair (stride=1). This is what most naive
    implementations do, and it overstates apparent "stickiness": since the
    regime label at t is derived from rolling-window features that barely
    change day to day, consecutive labels are highly autocorrelated and the
    diagonal of the resulting matrix is inflated.
  - stride-sampled: pairs sampled `stride` days apart with no overlap between
    consecutive sampled pairs, closer to independent observations.

Only the stride-sampled matrix should ever be used for trading decisions
(Volume II, Module 3) — the legacy matrix is retained purely for display /
comparison.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TransitionMatrixResult:
    matrix: pd.DataFrame  # index/columns are state labels, rows sum to 1
    counts: np.ndarray
    stationary_distribution: pd.Series
    entropy: float  # stationary-weighted average row entropy, in bits
    expected_duration: pd.Series  # expected number of steps spent in each state


def _encode(labels: pd.Series) -> tuple[np.ndarray, list]:
    states = sorted(labels.unique(), key=str)
    index = {s: i for i, s in enumerate(states)}
    encoded = labels.map(index).to_numpy()
    return encoded, states


def transition_counts(encoded: np.ndarray, n_states: int, stride: int = 1) -> np.ndarray:
    counts = np.zeros((n_states, n_states))
    for start in range(0, len(encoded) - stride, stride):
        i, j = encoded[start], encoded[start + stride]
        counts[i, j] += 1
    return counts


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Left eigenvector of P for eigenvalue 1, normalized to sum to 1."""
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(eigvals - 1))
    vec = np.real(eigvecs[:, idx])
    vec = np.clip(vec, 0, None)
    total = vec.sum()
    if total == 0:
        return np.full(P.shape[0], 1 / P.shape[0])
    return vec / total


def row_entropy_bits(P: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * np.log2(P), 0.0)
    return -terms.sum(axis=1)


def build_transition_matrix(labels: pd.Series, stride: int = 1) -> TransitionMatrixResult:
    encoded, states = _encode(labels)
    n_states = len(states)
    counts = transition_counts(encoded, n_states, stride=stride)

    row_sums = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums != 0)

    stat_dist = stationary_distribution(P)
    row_ent = row_entropy_bits(P)
    weighted_entropy = float(np.dot(stat_dist, row_ent))

    diag = np.diag(P)
    with np.errstate(divide="ignore"):
        expected_dur = np.where(diag < 1, 1 / (1 - diag), np.inf)

    return TransitionMatrixResult(
        matrix=pd.DataFrame(P, index=states, columns=states),
        counts=counts,
        stationary_distribution=pd.Series(stat_dist, index=states),
        entropy=weighted_entropy,
        expected_duration=pd.Series(expected_dur, index=states),
    )


def bootstrap_transition_matrix(
    labels: pd.Series,
    stride: int = 1,
    n_bootstrap: int = 500,
    block_size: int = 20,
    random_state: int = 0,
    ci: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Block bootstrap confidence intervals for each transition probability.

    Resamples the label sequence in contiguous blocks (not single points) so
    the bootstrap respects the sequence's own autocorrelation structure,
    rebuilds the transition matrix each time, and returns (lower, upper)
    percentile bounds at the given confidence level.
    """
    rng = np.random.default_rng(random_state)
    encoded, states = _encode(labels)
    n = len(encoded)
    n_states = len(states)
    n_blocks = max(1, n // block_size)

    samples = np.empty((n_bootstrap, n_states, n_states))
    for b in range(n_bootstrap):
        block_starts = rng.integers(0, max(1, n - block_size), size=n_blocks)
        resampled = np.concatenate([encoded[s : s + block_size] for s in block_starts])
        counts = transition_counts(resampled, n_states, stride=stride)
        row_sums = counts.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums != 0)
        samples[b] = P

    alpha = (1 - ci) / 2
    lower = np.nanpercentile(samples, 100 * alpha, axis=0)
    upper = np.nanpercentile(samples, 100 * (1 - alpha), axis=0)
    return (
        pd.DataFrame(lower, index=states, columns=states),
        pd.DataFrame(upper, index=states, columns=states),
    )
