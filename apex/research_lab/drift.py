"""Research-only drift detection (spec sections 16-18).

Compares RECENT observations against a HISTORICAL REFERENCE window with methods
appropriate to the data type:
    continuous variables  -> Population Stability Index (reference-decile bins) + two-sample KS test
    categorical (regime)  -> PSI over category frequencies + total-variation distance
    volatility            -> Welch mean-shift z and variance ratio (rolling mean/variance change)
    correlations          -> maximum absolute change in pairwise correlation
Statistical drift is EVIDENCE TO INVESTIGATE, never proof the strategy is broken:
a detector only ever produces a `ResearchEvent`; nothing here can touch the active
strategy, model, thresholds, universe, sizing or risk limits. Thresholds are
monitoring configuration (`DriftConfig`), not results-tuned parameters; PSI 0.10 /
0.25 are the conventional "moderate"/"significant shift" cut-offs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from apex.research_lab.common import Clock, JsonlStore, TriggerType, hash_of, to_plain, utc_now

SEVERITIES = ("NONE", "LOW", "MODERATE", "HIGH")


@dataclass(frozen=True)
class DriftConfig:
    psi_moderate: float = 0.10
    psi_high: float = 0.25
    psi_bins: int = 10
    ks_alpha: float = 0.01
    min_obs: int = 30
    mean_shift_z_moderate: float = 3.0
    mean_shift_z_high: float = 5.0
    variance_ratio_moderate: float = 2.0  # ratio (or its inverse) of current to reference variance
    variance_ratio_high: float = 4.0
    correlation_change_moderate: float = 0.30
    correlation_change_high: float = 0.50
    tv_moderate: float = 0.15
    tv_high: float = 0.30


@dataclass(frozen=True)
class DriftResult:
    detector: str  # feature | regime | signal | volatility | liquidity | spread | correlation | model_confidence | prediction
    target: str  # feature / asset / variable name
    method: str
    statistic: float | None
    p_value: float | None
    drifted: bool | None  # None when there was not enough data to say
    severity: str
    n_reference: int
    n_current: int
    status: str  # OK | INSUFFICIENT_DATA | UNAVAILABLE
    methodology: str
    trigger_type: str


DEFAULT_DRIFT_CONFIG = DriftConfig()


# ------------------------------------------------------------------ primitives
def psi_continuous_k(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> tuple[float, int]:
    """PSI and the number of bins actually used (reference quantiles can collapse)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return (0.0 if np.allclose(np.median(ref), np.median(cur)) else float("inf")), 1
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r))), len(edges) - 1


def psi_continuous(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    return psi_continuous_k(ref, cur, bins)[0]


def psi_is_beyond_sampling_noise(psi: float, k: int, n_ref: int, n_cur: int, alpha: float) -> bool:
    """PSI is (approximately) chi-square(k-1) / N_eff under NO drift, N_eff = n_ref*n_cur/(n_ref+n_cur). With small
    windows the conventional 0.10 cut-off alone would false-alarm; a PSI is only reported when it also exceeds this noise."""
    if not np.isfinite(psi):
        return True
    if k < 2:
        return False
    n_eff = n_ref * n_cur / (n_ref + n_cur)
    return bool(sps.chi2.sf(n_eff * psi, k - 1) < alpha)


def psi_categorical(ref: Sequence, cur: Sequence) -> tuple[float, float]:
    cats = sorted(set(ref) | set(cur), key=str)
    r = np.array([sum(1 for x in ref if x == k) for k in cats], float) / len(ref)
    c = np.array([sum(1 for x in cur if x == k) for k in cats], float) / len(cur)
    tv = float(0.5 * np.abs(r - c).sum())
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r))), tv


def _sev_psi(psi: float, cfg: DriftConfig) -> str:
    return "HIGH" if psi >= cfg.psi_high else "MODERATE" if psi >= cfg.psi_moderate else "NONE"


def _clean(x: pd.Series | np.ndarray | Sequence) -> np.ndarray:
    a = np.asarray(pd.Series(x).dropna(), float)
    return a[np.isfinite(a)]


def _insufficient(detector: str, target: str, method: str, nr: int, nc: int, trig: TriggerType, why: str = "") -> DriftResult:
    return DriftResult(detector, target, method, None, None, None, "NONE", nr, nc, "INSUFFICIENT_DATA", f"needs >= min_obs in both windows. {why}".strip(), trig.value)


def continuous_drift(detector: str, target: str, ref, cur, cfg: DriftConfig, trig: TriggerType) -> list[DriftResult]:
    r, c = _clean(ref), _clean(cur)
    out: list[DriftResult] = []
    if len(r) < cfg.min_obs or len(c) < cfg.min_obs:
        return [_insufficient(detector, target, "PSI+KS", len(r), len(c), trig)]
    psi, k = psi_continuous_k(r, c, cfg.psi_bins)
    real = psi_is_beyond_sampling_noise(psi, k, len(r), len(c), cfg.ks_alpha)
    sev = ("HIGH" if not np.isfinite(psi) else _sev_psi(psi, cfg)) if real else "NONE"
    out.append(DriftResult(detector, target, "PSI", psi if np.isfinite(psi) else None, None, sev != "NONE", sev, len(r), len(c), "OK",
                           f"Population Stability Index over {cfg.psi_bins} reference-quantile bins; moderate >= {cfg.psi_moderate}, high >= {cfg.psi_high}; "
                           f"reported only when beyond sampling noise (chi-square approximation, alpha {cfg.ks_alpha})", trig.value))
    ks = sps.ks_2samp(r, c)
    ks_sev = "NONE" if ks.pvalue >= cfg.ks_alpha else ("HIGH" if ks.pvalue < cfg.ks_alpha / 100 else "MODERATE")
    out.append(DriftResult(detector, target, "KS", float(ks.statistic), float(ks.pvalue), ks.pvalue < cfg.ks_alpha, ks_sev, len(r), len(c), "OK",
                           f"two-sample Kolmogorov-Smirnov, drift flagged at p < {cfg.ks_alpha}", trig.value))
    return out


def categorical_drift(detector: str, target: str, ref, cur, cfg: DriftConfig, trig: TriggerType) -> list[DriftResult]:
    r, c = [x for x in ref if pd.notna(x)], [x for x in cur if pd.notna(x)]
    if len(r) < cfg.min_obs or len(c) < cfg.min_obs:
        return [_insufficient(detector, target, "PSI+TV", len(r), len(c), trig)]
    psi, tv = psi_categorical(r, c)
    k = len(set(r) | set(c))
    sev_psi = _sev_psi(psi, cfg) if psi_is_beyond_sampling_noise(psi, k, len(r), len(c), cfg.ks_alpha) else "NONE"
    sev_tv = "HIGH" if tv >= cfg.tv_high else "MODERATE" if tv >= cfg.tv_moderate else "NONE"
    return [
        DriftResult(detector, target, "PSI", psi, None, sev_psi != "NONE", sev_psi, len(r), len(c), "OK", "PSI over category frequencies", trig.value),
        DriftResult(detector, target, "TOTAL_VARIATION", tv, None, sev_tv != "NONE", sev_tv, len(r), len(c), "OK",
                    f"total-variation distance between category frequencies; moderate >= {cfg.tv_moderate}, high >= {cfg.tv_high}", trig.value),
    ]


def level_variance_drift(detector: str, target: str, ref, cur, cfg: DriftConfig, trig: TriggerType) -> list[DriftResult]:
    r, c = _clean(ref), _clean(cur)
    if len(r) < cfg.min_obs or len(c) < cfg.min_obs:
        return [_insufficient(detector, target, "MEAN_VAR_SHIFT", len(r), len(c), trig)]
    t = sps.ttest_ind(c, r, equal_var=False)
    z = float(abs(t.statistic))
    sev_m = "HIGH" if z >= cfg.mean_shift_z_high else "MODERATE" if z >= cfg.mean_shift_z_moderate else "NONE"
    vr = float(np.var(c, ddof=1) / max(np.var(r, ddof=1), 1e-18))
    ratio = max(vr, 1 / vr) if vr > 0 else float("inf")
    sev_v = "HIGH" if ratio >= cfg.variance_ratio_high else "MODERATE" if ratio >= cfg.variance_ratio_moderate else "NONE"
    return [
        DriftResult(detector, target, "MEAN_SHIFT_Z", z, float(t.pvalue), sev_m != "NONE", sev_m, len(r), len(c), "OK",
                    f"Welch t statistic |z| of current vs reference mean; moderate >= {cfg.mean_shift_z_moderate}, high >= {cfg.mean_shift_z_high}", trig.value),
        DriftResult(detector, target, "VARIANCE_RATIO", ratio if np.isfinite(ratio) else None, None, sev_v != "NONE", sev_v, len(r), len(c), "OK",
                    f"max(var_cur/var_ref, inverse); moderate >= {cfg.variance_ratio_moderate}, high >= {cfg.variance_ratio_high}", trig.value),
    ]


# ------------------------------------------------------------------ detectors
def detect_feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    out: list[DriftResult] = []
    for col in [c for c in ref.columns if c in cur.columns]:
        out += continuous_drift("feature", str(col), ref[col], cur[col], cfg, TriggerType.FEATURE_DRIFT)
    return out


def detect_regime_drift(ref_labels: pd.Series, cur_labels: pd.Series, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    return categorical_drift("regime", "regime_frequency", list(ref_labels.dropna()), list(cur_labels.dropna()), cfg, TriggerType.REGIME_DRIFT)


def detect_signal_drift(ref: pd.Series, cur: pd.Series, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG, name: str = "signal") -> list[DriftResult]:
    return continuous_drift("signal", name, ref, cur, cfg, TriggerType.MODEL_CONFIDENCE_DRIFT)


def detect_model_confidence_drift(ref: pd.Series, cur: pd.Series, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    return continuous_drift("model_confidence", "confidence", ref, cur, cfg, TriggerType.MODEL_CONFIDENCE_DRIFT)


def detect_prediction_drift(ref: pd.Series, cur: pd.Series, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    return continuous_drift("prediction", "expected_return", ref, cur, cfg, TriggerType.MODEL_CONFIDENCE_DRIFT)


def detect_volatility_drift(ref_close: pd.Series, cur_close: pd.Series, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG, window: int = 20) -> list[DriftResult]:
    def rv(c: pd.Series) -> pd.Series:
        return np.log(c / c.shift(1)).rolling(window).std() * np.sqrt(252)
    return level_variance_drift("volatility", "realized_vol", rv(ref_close), rv(cur_close), cfg, TriggerType.REGIME_DRIFT)


def detect_liquidity_drift(ref_volume: pd.Series, cur_volume: pd.Series, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    return continuous_drift("liquidity", "volume", ref_volume, cur_volume, cfg, TriggerType.LIQUIDITY_DRIFT)


def detect_spread_drift(ref_spread: pd.Series | None, cur_spread: pd.Series | None, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    if ref_spread is None or cur_spread is None:
        return [DriftResult("spread", "bid_ask_spread", "KS", None, None, None, "NONE", 0, 0, "UNAVAILABLE", "no spread series supplied (daily OHLCV has no quotes)",
                            TriggerType.COST_DRIFT.value)]
    return continuous_drift("spread", "bid_ask_spread", ref_spread, cur_spread, cfg, TriggerType.COST_DRIFT)


def detect_correlation_drift(ref_returns: pd.DataFrame, cur_returns: pd.DataFrame, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    cols = [c for c in ref_returns.columns if c in cur_returns.columns]
    r, c = ref_returns[cols].dropna(), cur_returns[cols].dropna()
    if len(cols) < 2 or len(r) < cfg.min_obs or len(c) < cfg.min_obs:
        return [_insufficient("correlation", "pairwise", "MAX_ABS_CORR_CHANGE", len(r), len(c), TriggerType.FEATURE_DRIFT)]
    diff = (c.corr() - r.corr()).abs().to_numpy()
    iu = np.triu_indices(len(cols), 1)
    worst = float(np.nanmax(diff[iu]))
    sev = "HIGH" if worst >= cfg.correlation_change_high else "MODERATE" if worst >= cfg.correlation_change_moderate else "NONE"
    return [DriftResult("correlation", "pairwise", "MAX_ABS_CORR_CHANGE", worst, None, sev != "NONE", sev, len(r), len(c), "OK",
                        f"largest absolute change in any pairwise correlation; moderate >= {cfg.correlation_change_moderate}, high >= {cfg.correlation_change_high}",
                        TriggerType.FEATURE_DRIFT.value)]


def run_market_drift(ref_ohlcv: pd.DataFrame, cur_ohlcv: pd.DataFrame, ref_features: pd.DataFrame | None = None, cur_features: pd.DataFrame | None = None,
                     ref_regimes: pd.Series | None = None, cur_regimes: pd.Series | None = None, cfg: DriftConfig = DEFAULT_DRIFT_CONFIG) -> list[DriftResult]:
    out = detect_volatility_drift(ref_ohlcv["close"], cur_ohlcv["close"], cfg) + detect_liquidity_drift(ref_ohlcv["volume"], cur_ohlcv["volume"], cfg)
    if ref_features is not None and cur_features is not None:
        out += detect_feature_drift(ref_features, cur_features, cfg)
    if ref_regimes is not None and cur_regimes is not None:
        out += detect_regime_drift(ref_regimes, cur_regimes, cfg)
    return out


# ------------------------------------------------------------------ research events
@dataclass(frozen=True)
class ResearchEvent:
    event_id: str
    kind: str  # DRIFT | PERFORMANCE_DRIFT
    trigger_type: str
    severity: str
    target: str
    summary: dict
    created_at: str
    active_strategy_modified: bool = False  # always False: a research event never changes the active strategy


def event_from_drift(r: DriftResult, when: str, context: str = "") -> ResearchEvent | None:
    if r.status != "OK" or not r.drifted:
        return None
    eid = "EVT-" + hash_of({"d": r.detector, "t": r.target, "m": r.method, "c": context, "w": when[:10]})[:12]
    return ResearchEvent(eid, "DRIFT", r.trigger_type, r.severity, f"{r.detector}:{r.target}", to_plain(r), when)


class ResearchEventStore:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    def record(self, event: ResearchEvent) -> bool:
        if any(r["event_id"] == event.event_id for r in self._store.read_all()):
            return False
        self._store.append(to_plain(event))
        return True

    def all(self) -> list[dict]:
        return self._store.read_all()
