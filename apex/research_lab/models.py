"""Challenger model framework (spec sections 9, 10, 36).

`ModelAdapter` gives every model family one interface (fit / predict /
predict_proba / metadata) plus a JSON state, so a fitted model can be stored as
a hashed artifact and re-loaded WITHOUT pickle or any code execution: only
whitelisted families (`KNOWN_FAMILIES`) can be constructed from an artifact.

Families reuse what already exists in APEX -- `MomentumModel`,
`MeanReversionModel` and `EnsembleModel` (the frozen V1 ensemble) -- plus one
tiny numpy-only ridge regression that consumes the engineered feature matrix
(the existing models ignore `features`, so a FEATURE_TEST needs at least one
feature-consuming family). No new ML library is introduced. All families are
deterministic; `random_seed` is recorded and used by the statistical tests.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import norm

from apex.ensemble.aggregation import EnsembleModel
from apex.models.base import AlphaOutput
from apex.models.linear_alpha import MIN_TRAIN_OBSERVATIONS, InsufficientTrainingDataError, LinearAlphaModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.research_lab.common import IntegrityError, SpecError, canonical_json, sha256_hex, to_plain

KNOWN_FAMILIES = ("APEX_ENSEMBLE", "MOMENTUM", "MEAN_REVERSION", "RIDGE_FEATURES")


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    model_family: str
    hyperparameters: Mapping[str, Any]
    training_period: Mapping[str, str] | None
    feature_set_version: str
    random_seed: int
    artifact_hash: str | None
    code_version: str


class ModelAdapter(ABC):
    family: str

    def __init__(self, hyperparameters: Mapping[str, Any] | None = None, feature_set_version: str = "UNSPECIFIED", random_seed: int = 0,
                 code_version: str = "UNKNOWN") -> None:
        self.hyperparameters = dict(sorted((hyperparameters or {}).items()))
        self.feature_set_version = feature_set_version
        self.random_seed = random_seed
        self.code_version = code_version
        self.training_period: dict[str, str] | None = None
        self._fitted = False

    # -- interface ---------------------------------------------------------------------------
    @abstractmethod
    def _fit(self, features: pd.DataFrame, close: pd.Series) -> None: ...

    @abstractmethod
    def predict(self, features: pd.DataFrame, close: pd.Series) -> AlphaOutput: ...

    @abstractmethod
    def get_state(self) -> dict: ...

    @abstractmethod
    def set_state(self, state: Mapping[str, Any]) -> None: ...

    def fit(self, features: pd.DataFrame, close: pd.Series, training_period: Mapping[str, str] | None = None) -> "ModelAdapter":
        """`features`/`close` must be a training-only slice (the walk-forward
        engine guarantees it and the leakage checks verify it)."""
        self._fit(features, close)
        self._fitted = True
        if training_period is not None:
            self.training_period = dict(training_period)
        elif len(close):
            self.training_period = {"start": str(close.index[0].date()), "end": str(close.index[-1].date())}
        return self

    def predict_proba(self, features: pd.DataFrame, close: pd.Series) -> pd.Series:
        return self.predict(features, close).probability_positive

    # -- identity ---------------------------------------------------------------------------
    def artifact_payload(self) -> dict:
        if not self._fitted:
            raise RuntimeError(f"{self.family}: cannot build an artifact before fit()")
        return {
            "family": self.family, "hyperparameters": self.hyperparameters, "state": self.get_state(),
            "feature_set_version": self.feature_set_version, "training_period": self.training_period, "random_seed": self.random_seed,
            "code_version": self.code_version,
        }

    def artifact_hash(self) -> str:
        return sha256_hex(canonical_json(self.artifact_payload()))

    def metadata(self) -> ModelMetadata:
        ahash = self.artifact_hash() if self._fitted else None
        ident = sha256_hex(canonical_json({"f": self.family, "h": self.hyperparameters, "t": self.training_period, "fs": self.feature_set_version,
                                            "s": self.random_seed}))[:10]
        return ModelMetadata(f"{self.family}-{ident}", self.family, dict(self.hyperparameters), self.training_period, self.feature_set_version,
                             self.random_seed, ahash, self.code_version)


# ------------------------------------------------------------------ linear (existing APEX) families
class _EnsembleBackedAdapter(ModelAdapter):
    """Wraps the existing `EnsembleModel` over Momentum / MeanReversion models."""

    def _build(self) -> EnsembleModel:
        raise NotImplementedError

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self._ensemble: EnsembleModel = self._build()

    def _fit(self, features: pd.DataFrame, close: pd.Series) -> None:
        self._ensemble = self._build()  # always refit from scratch: no state carried over a previous training window
        self._ensemble.fit(features, close)

    def predict(self, features: pd.DataFrame, close: pd.Series) -> AlphaOutput:
        out = self._ensemble.predict(features, close)
        return AlphaOutput(out.expected_return, out.probability_positive, out.confidence, out.expected_volatility)

    def get_state(self) -> dict:
        models = {}
        for m in self._ensemble.models:
            assert isinstance(m, LinearAlphaModel)
            models[m.name] = {"slope": m._slope, "intercept": m._intercept, "resid_std": m._resid_std}
        return {"weights": dict(self._ensemble.weights), "models": models}

    def set_state(self, state: Mapping[str, Any]) -> None:
        self._ensemble = self._build()
        for m in self._ensemble.models:
            s = state["models"][m.name]
            assert isinstance(m, LinearAlphaModel)
            m._slope, m._intercept, m._resid_std = s["slope"], s["intercept"], s["resid_std"]
        self._ensemble.weights = dict(state["weights"])
        self._fitted = True


class ApexEnsembleAdapter(_EnsembleBackedAdapter):
    family = "APEX_ENSEMBLE"

    def _build(self) -> EnsembleModel:
        h = self.hyperparameters
        horizon = int(h.get("horizon", 5))
        return EnsembleModel([MomentumModel(lookback=int(h.get("momentum_lookback", 20)), horizon=horizon),
                              MeanReversionModel(window=int(h.get("mean_reversion_window", 20)), horizon=horizon)])


class MomentumAdapter(_EnsembleBackedAdapter):
    family = "MOMENTUM"

    def _build(self) -> EnsembleModel:
        return EnsembleModel([MomentumModel(lookback=int(self.hyperparameters.get("lookback", 20)), horizon=int(self.hyperparameters.get("horizon", 5)))])


class MeanReversionAdapter(_EnsembleBackedAdapter):
    family = "MEAN_REVERSION"

    def _build(self) -> EnsembleModel:
        return EnsembleModel([MeanReversionModel(window=int(self.hyperparameters.get("window", 20)), horizon=int(self.hyperparameters.get("horizon", 5)))])


# ------------------------------------------------------------------ feature-consuming ridge (numpy only)
class RidgeFeatureAdapter(ModelAdapter):
    """Closed-form ridge regression of forward return on the engineered feature
    matrix. Hyperparameters: `alpha` (penalty), `horizon`, `feature_names`
    (defaults to every column supplied). Purely causal at prediction time: row t
    is a function of features row t only."""

    family = "RIDGE_FEATURES"

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self._names: list[str] | None = None
        self._coef: np.ndarray | None = None
        self._x_mean: np.ndarray | None = None
        self._y_mean: float | None = None
        self._resid_std: float | None = None

    def _cols(self, features: pd.DataFrame) -> list[str]:
        names = self.hyperparameters.get("feature_names")
        cols = list(names) if names else list(features.columns)
        missing = [c for c in cols if c not in features.columns]
        if missing:
            raise SpecError(f"RIDGE_FEATURES: features missing {missing}")
        return cols

    def _fit(self, features: pd.DataFrame, close: pd.Series) -> None:
        horizon = int(self.hyperparameters.get("horizon", 5))
        alpha = float(self.hyperparameters.get("alpha", 1.0))
        cols = self._cols(features)
        y = close.shift(-horizon) / close - 1
        frame = pd.concat([features[cols], y.rename("__y")], axis=1).dropna()
        if len(frame) < MIN_TRAIN_OBSERVATIONS:
            raise InsufficientTrainingDataError(f"ridge: only {len(frame)} usable rows, need >= {MIN_TRAIN_OBSERVATIONS}")
        X, yv = frame[cols].to_numpy(float), frame["__y"].to_numpy(float)
        x_mean, y_mean = X.mean(axis=0), float(yv.mean())
        Xc, yc = X - x_mean, yv - y_mean
        coef = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(len(cols)), Xc.T @ yc)
        resid = yc - Xc @ coef
        self._names, self._coef, self._x_mean, self._y_mean = cols, coef, x_mean, y_mean
        self._resid_std = max(float(resid.std(ddof=1)), 1e-8)

    def predict(self, features: pd.DataFrame, close: pd.Series) -> AlphaOutput:
        if self._coef is None or self._names is None:
            raise RuntimeError("ridge: fit() first")
        X = features[self._names].to_numpy(float)
        er = pd.Series((X - self._x_mean) @ self._coef + self._y_mean, index=features.index).reindex(close.index)
        z = er / self._resid_std
        prob = pd.Series(norm.cdf(z), index=close.index).where(er.notna())
        conf = pd.Series(2 * norm.cdf(z.abs()) - 1, index=close.index).where(er.notna())
        vol = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(252)
        return AlphaOutput(er, prob, conf, vol)

    def get_state(self) -> dict:
        assert self._coef is not None and self._x_mean is not None
        return {"names": self._names, "coef": [float(c) for c in self._coef], "x_mean": [float(c) for c in self._x_mean], "y_mean": self._y_mean,
                "resid_std": self._resid_std}

    def set_state(self, state: Mapping[str, Any]) -> None:
        self._names, self._coef = list(state["names"]), np.asarray(state["coef"], float)
        self._x_mean, self._y_mean, self._resid_std = np.asarray(state["x_mean"], float), float(state["y_mean"]), float(state["resid_std"])
        self._fitted = True


_FAMILY_CLASSES: dict[str, type[ModelAdapter]] = {
    "APEX_ENSEMBLE": ApexEnsembleAdapter, "MOMENTUM": MomentumAdapter, "MEAN_REVERSION": MeanReversionAdapter, "RIDGE_FEATURES": RidgeFeatureAdapter,
}
assert tuple(_FAMILY_CLASSES) == KNOWN_FAMILIES


def create_adapter(family: str, hyperparameters: Mapping[str, Any] | None = None, feature_set_version: str = "UNSPECIFIED", random_seed: int = 0,
                   code_version: str = "UNKNOWN") -> ModelAdapter:
    """The ONLY way a model is constructed from a name -- whitelist enforced."""
    if family not in _FAMILY_CLASSES:
        raise SpecError(f"model family {family!r} is not a whitelisted APEX family {KNOWN_FAMILIES}")
    return _FAMILY_CLASSES[family](hyperparameters, feature_set_version, random_seed, code_version)


# ------------------------------------------------------------------ artifact store
class ArtifactStore:
    """Content-addressed model artifacts: the file name IS the SHA-256 of its
    bytes, so any corruption or substitution is detected on load."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)

    def path_for(self, artifact_hash: str) -> Path:
        return self.dir / f"{artifact_hash}.json"

    def save(self, adapter: ModelAdapter) -> str:
        payload = canonical_json(adapter.artifact_payload())
        h = sha256_hex(payload)
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.path_for(h)
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(p)  # atomic on POSIX: a crash never leaves a half-written artifact under its final name
        return h

    def verify(self, artifact_hash: str) -> bool:
        p = self.path_for(artifact_hash)
        return p.exists() and sha256_hex(p.read_bytes()) == artifact_hash

    # -- bundles: one content-addressed record naming the per-asset artifacts of a candidate
    def save_bundle(self, members: Mapping[str, str], meta: Mapping[str, Any] | None = None) -> str:
        payload = canonical_json({"kind": "BUNDLE", "members": dict(sorted(members.items())), "meta": dict(meta or {})})
        h = sha256_hex(payload)
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.path_for(h)
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(p)
        return h

    def load_bundle(self, bundle_hash: str) -> dict[str, ModelAdapter]:
        p = self.path_for(bundle_hash)
        if not p.exists():
            raise IntegrityError(f"bundle {bundle_hash[:12]} not found")
        raw = p.read_bytes()
        if sha256_hex(raw) != bundle_hash:
            raise IntegrityError(f"bundle {bundle_hash[:12]} is corrupt (content hash mismatch)")
        import json
        d = json.loads(raw)
        if d.get("kind") != "BUNDLE":
            raise IntegrityError(f"{bundle_hash[:12]} is not a bundle")
        return {t: self.load(h) for t, h in d["members"].items()}

    # -- configuration artifacts: the frozen production strategy (APEX-V1) refits daily, so it has no fitted parameters to
    # store; its FROZEN CONFIGURATION is stored content-addressed instead, so it can be verified and rolled back to like any artifact.
    def save_config(self, config: Mapping[str, Any]) -> str:
        payload = canonical_json({"kind": "CONFIG", "config": dict(config)})
        h = sha256_hex(payload)
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.path_for(h)
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(p)
        return h

    def verify_config(self, config_hash: str) -> bool:
        p = self.path_for(config_hash)
        if not p.exists() or sha256_hex(p.read_bytes()) != config_hash:
            return False
        import json
        return json.loads(p.read_bytes()).get("kind") == "CONFIG"

    def verify_any(self, artifact_hash: str) -> bool:
        return self.verify(artifact_hash) or self.verify_bundle(artifact_hash) or self.verify_config(artifact_hash)

    def verify_bundle(self, bundle_hash: str) -> bool:
        try:
            self.load_bundle(bundle_hash)
            return True
        except IntegrityError:
            return False

    def load(self, artifact_hash: str) -> ModelAdapter:
        p = self.path_for(artifact_hash)
        if not p.exists():
            raise IntegrityError(f"artifact {artifact_hash[:12]} not found")
        raw = p.read_bytes()
        if sha256_hex(raw) != artifact_hash:
            raise IntegrityError(f"artifact {artifact_hash[:12]} is corrupt (content hash mismatch)")
        import json
        d = json.loads(raw)
        adapter = create_adapter(d["family"], d["hyperparameters"], d["feature_set_version"], d["random_seed"], d["code_version"])
        adapter.set_state(d["state"])
        adapter.training_period = d.get("training_period")
        return adapter


def fit_config(family: str, hyperparameters: Mapping[str, Any], features: pd.DataFrame, close: pd.Series, feature_set_version: str, seed: int,
               code_version: str, training_period: Mapping[str, str] | None = None) -> ModelAdapter:
    return create_adapter(family, hyperparameters, feature_set_version, seed, code_version).fit(features, close, training_period)


__all__ = ["KNOWN_FAMILIES", "ModelAdapter", "ModelMetadata", "ArtifactStore", "create_adapter", "fit_config", "to_plain"]
