"""Research feature snapshots and the feature-set registry (spec section 8).

A feature set is RESEARCH_ONLY until the promotion process marks it ACTIVE;
the active-model manifest refuses a feature set that is not ACTIVE, so the
active model can never silently start consuming a newly added feature.

`build_feature_matrix` reuses `apex.features.engineering` (causal trailing
z-score). The deliberately leaky `FULL_SAMPLE` normalization exists only so the
leakage checks have a real post-period-normalization pipeline to detect.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apex.features.engineering import build_features, normalize
from apex.research_lab.common import Clock, GovernanceError, IntegrityError, JsonlStore, SpecError, hash_of, to_plain, utc_now
from apex.research_lab.spec import FeatureSetSpec

RESEARCH_ONLY = "RESEARCH_ONLY"
ACTIVE = "ACTIVE"

#: The frozen APEX-V1 model consumes only close-price indicators inside the
#: model (momentum 20 / mean reversion 20); it takes no engineered feature matrix.
V1_FEATURE_SET = FeatureSetSpec(
    feature_set_version="V1-CLOSE-ONLY", feature_names=(), feature_parameters={"momentum_lookback": 20, "mean_reversion_window": 20},
    normalization_method="NONE", normalization_fit_scope="TRAILING_CAUSAL", missing_value_method="DROP_ROWS", lookback_windows=(20,),
)


def build_feature_matrix(fset: FeatureSetSpec, ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix for `fset`. Empty feature set -> an empty frame on the OHLCV index."""
    if not fset.feature_names:
        return ohlcv[[]]
    raw = build_features(ohlcv)
    unknown = [n for n in fset.feature_names if n not in raw.columns]
    if unknown:
        raise SpecError(f"unknown engineered features {unknown}")
    raw = raw[list(fset.feature_names)]
    if fset.normalization_fit_scope == "FULL_SAMPLE":  # deliberately non-causal (used to exercise leakage detection)
        return (raw - raw.mean()) / raw.std().replace(0, pd.NA)
    if fset.normalization_method == "NONE":
        return raw
    window = int(fset.feature_parameters.get("normalization_window", 252))
    return normalize(raw, window=window, min_periods=int(fset.feature_parameters.get("min_periods", 60)))


class FeatureSetRegistry:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    def _state(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for r in self._store.read_all():
            if r["event"] == "REGISTERED":
                out[r["feature_set_version"]] = {"spec": r["spec"], "hash": r["hash"], "status": RESEARCH_ONLY, "registered_at": r["at"], "activated_by": None}
            elif r["event"] == "ACTIVATED":
                out[r["feature_set_version"]]["status"] = ACTIVE
                out[r["feature_set_version"]]["activated_by"] = r["promotion_id"]
        return out

    def register(self, fset: FeatureSetSpec, active_baseline: bool = False) -> str:
        """Immutable: re-registering a version with different content is refused.
        `active_baseline=True` is only for the frozen V1 feature set, which was
        active before this registry existed."""
        h = hash_of(fset)
        existing = self._state().get(fset.feature_set_version)
        if existing is not None:
            if existing["hash"] != h:
                raise GovernanceError(f"feature set {fset.feature_set_version!r} already registered with different content (immutable)")
            return h
        self._store.append({"event": "REGISTERED", "feature_set_version": fset.feature_set_version, "hash": h, "spec": to_plain(fset), "at": self._clock().isoformat()})
        if active_baseline:
            self._store.append({"event": "ACTIVATED", "feature_set_version": fset.feature_set_version, "promotion_id": "BASELINE", "at": self._clock().isoformat()})
        return h

    def get(self, version: str) -> dict | None:
        return self._state().get(version)

    def status(self, version: str) -> str | None:
        s = self._state().get(version)
        return None if s is None else s["status"]

    def is_research_only(self, version: str) -> bool:
        return self.status(version) == RESEARCH_ONLY

    def mark_active(self, version: str, promotion_id: str) -> None:
        """Called only by the promotion process (apex.research_lab.promotion)."""
        if version not in self._state():
            raise IntegrityError(f"feature set {version!r} is not registered")
        self._store.append({"event": "ACTIVATED", "feature_set_version": version, "promotion_id": promotion_id, "at": self._clock().isoformat()})
