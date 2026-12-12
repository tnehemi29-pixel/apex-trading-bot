"""Module 3 orchestration: three independent regime detectors vote on the
current regime.

  A. Traditional Markov chain — operating on the rule-based threshold regime
     labels (Bull/Bear x Low/High Vol), both legacy (stride=1) and
     stride-sampled transition matrices computed for comparison, only the
     stride-sampled one usable for anything downstream.
  B. Hidden Markov Model — learns its own states directly from
     [trailing_return, realized_vol], state count chosen by BIC, states named
     with the same Bull/Bear x Vol convention as clustering for comparability.
  C. Clustering (GMM) — same feature space as B, independent learned states,
     state count also chosen by BIC.

Each method's *current* regime name is compared; the plurality name is the
consensus, and agreement % is the fraction of the three methods that landed
on it. Low agreement means low regime-confidence.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import hmm_model as hmm
from . import labeling
from . import markov_chain as mc


@dataclass
class RegimeResult:
    current_regime: str
    agreement: float  # fraction of {A, B, C} agreeing with the consensus, in [1/3, 1]
    votes: dict[str, str]  # method -> its current regime name
    legacy_transition_matrix: pd.DataFrame
    stride_transition_matrix: pd.DataFrame
    stride_stationary_distribution: pd.Series
    stride_entropy: float
    stride_expected_duration: pd.Series
    hmm_n_states: int
    hmm_bic_by_n: dict[int, float]
    hmm_vs_threshold_agreement: float
    gmm_n_states: int
    gmm_bic_by_k: dict[int, float]


def run_regime_detection(
    close: pd.Series,
    stride: int = 20,
    return_window: int = 20,
    vol_window: int = 20,
    random_state: int = 0,
) -> RegimeResult:
    # --- shared feature space for B and C ---
    features = labeling.regime_feature_matrix(close, return_window, vol_window)
    X = features.to_numpy()
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    X_std = (X - mu) / sigma

    # --- A: threshold-rule regime + Markov chain over it ---
    threshold_labels = labeling.threshold_regime(close, return_window, vol_window)
    legacy = mc.build_transition_matrix(threshold_labels, stride=1)
    strided = mc.build_transition_matrix(threshold_labels, stride=stride)
    current_a = threshold_labels.iloc[-1]

    # --- C: clustering (GMM), BIC-selected k ---
    gmm_model, gmm_bic_by_k = labeling.select_k_gmm(X_std, random_state=random_state)
    gmm_raw_labels = gmm_model.predict(X_std)
    gmm_name_map = labeling.name_clusters(gmm_model.means_, mu, sigma)
    gmm_named = pd.Series([gmm_name_map[s] for s in gmm_raw_labels], index=features.index)
    current_c = gmm_named.iloc[-1]

    # --- B: HMM, BIC-selected n_states ---
    hmm_best_model, hmm_bic_by_n = hmm.fit_best_hmm(X_std, random_state=random_state)
    hmm_raw_states = hmm.hmm_state_sequence(hmm_best_model, X_std)
    hmm_name_map = labeling.name_clusters(hmm_best_model.means_, mu, sigma)
    hmm_named = pd.Series([hmm_name_map[s] for s in hmm_raw_states], index=features.index)
    current_b = hmm_named.iloc[-1]

    # HMM-vs-threshold sanity check (Module 3B): compare on their common index
    common_idx = hmm_named.index.intersection(threshold_labels.index)
    hmm_threshold_agreement = float(
        (hmm_named.loc[common_idx].to_numpy() == threshold_labels.loc[common_idx].to_numpy()).mean()
    )

    votes = {"markov_chain": current_a, "hmm": current_b, "clustering": current_c}
    consensus_regime, agreement = _plurality_vote(votes)

    return RegimeResult(
        current_regime=consensus_regime,
        agreement=agreement,
        votes=votes,
        legacy_transition_matrix=legacy.matrix,
        stride_transition_matrix=strided.matrix,
        stride_stationary_distribution=strided.stationary_distribution,
        stride_entropy=strided.entropy,
        stride_expected_duration=strided.expected_duration,
        hmm_n_states=hmm_best_model.n_components,
        hmm_bic_by_n=hmm_bic_by_n,
        hmm_vs_threshold_agreement=hmm_threshold_agreement,
        gmm_n_states=gmm_model.n_components,
        gmm_bic_by_k=gmm_bic_by_k,
    )


def _plurality_vote(votes: dict[str, str]) -> tuple[str, float]:
    names, counts = np.unique(list(votes.values()), return_counts=True)
    winner = names[np.argmax(counts)]
    agreement = counts.max() / len(votes)
    return str(winner), float(agreement)
