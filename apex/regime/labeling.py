"""Regime labeling shared by the clustering vote and as the discrete state
sequence the Markov chain is built on (Module 3, methods A and C).
"""

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

DEFAULT_K_RANGE = range(2, 7)


def regime_feature_matrix(close: pd.Series, return_window: int = 20, vol_window: int = 20) -> pd.DataFrame:
    """The minimal feature set regimes are clustered on: trailing return and
    realized volatility. Kept intentionally small — regime detection should
    be driven by a compact, interpretable state, not the full feature set.
    """
    log_returns = np.log(close / close.shift(1))
    trailing_return = close.pct_change(return_window)
    realized_vol = log_returns.rolling(vol_window).std() * np.sqrt(252)
    out = pd.DataFrame({"trailing_return": trailing_return, "realized_vol": realized_vol})
    return out.dropna()


def select_k_gmm(X: np.ndarray, k_range=DEFAULT_K_RANGE, random_state: int = 0) -> tuple[GaussianMixture, dict[int, float]]:
    """Fit a GMM for each k in k_range, select the one minimizing BIC."""
    bic_by_k: dict[int, float] = {}
    best_model = None
    best_bic = np.inf
    for k in k_range:
        model = GaussianMixture(n_components=k, covariance_type="full", random_state=random_state, n_init=4)
        model.fit(X)
        bic = model.bic(X)
        bic_by_k[k] = bic
        if bic < best_bic:
            best_bic = bic
            best_model = model
    assert best_model is not None
    return best_model, bic_by_k


def cluster_regimes(features: pd.DataFrame, k_range=DEFAULT_K_RANGE, random_state: int = 0):
    """Cluster on standardized [trailing_return, realized_vol] via GMM,
    choosing the number of regimes by BIC rather than hardcoding it.

    Returns (labels: pd.Series aligned to `features.index`, model, bic_by_k, name_map).
    """
    X = features.to_numpy()
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    X_std = (X - mu) / sigma

    model, bic_by_k = select_k_gmm(X_std, k_range=k_range, random_state=random_state)
    raw_labels = model.predict(X_std)

    name_map = name_clusters(model.means_, mu, sigma)
    labels = pd.Series(raw_labels, index=features.index, name="regime_id")
    return labels, model, bic_by_k, name_map


def name_clusters(means_std: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> dict[int, str]:
    """Translate cluster centroids back to human-readable Bull/Bear x Low/High
    Vol names based on the sign of trailing return and a median split on vol.
    This is a Phase-1 simplification of the full nine-regime taxonomy in
    Volume II (Compression/Expansion/Recovery/Panic/etc. need richer features
    than [return, vol] alone and aren't implemented yet).
    """
    means = means_std * sigma + mu  # back to original units
    vol_median = np.median(means[:, 1])
    name_map = {}
    for i, (ret, vol) in enumerate(means):
        bull_bear = "Bull" if ret >= 0 else "Bear"
        vol_level = "High Vol" if vol >= vol_median else "Low Vol"
        name_map[i] = f"{bull_bear} / {vol_level}"
    return name_map


def threshold_regime(close: pd.Series, return_window: int = 20, vol_window: int = 20) -> pd.Series:
    """Simple, non-learned baseline regime classifier used as a sanity check
    against the HMM (Module 3B): Bull/Bear from trailing return sign, Low/High
    Vol from a trailing median split, computed causally (expanding median).
    """
    log_returns = np.log(close / close.shift(1))
    trailing_return = close.pct_change(return_window)
    realized_vol = log_returns.rolling(vol_window).std() * np.sqrt(252)

    expanding_vol_median = realized_vol.expanding(min_periods=vol_window * 2).median()

    bull_bear = np.where(trailing_return >= 0, "Bull", "Bear")
    vol_level = np.where(realized_vol >= expanding_vol_median, "High Vol", "Low Vol")

    labels = pd.Series([f"{b} / {v}" for b, v in zip(bull_bear, vol_level)], index=close.index)
    return labels.loc[trailing_return.dropna().index.intersection(expanding_vol_median.dropna().index)]
