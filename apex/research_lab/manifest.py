"""Immutable, versioned active-model manifest and the paper-engine guard
(spec sections 25, 26, 36).

The paper-trading engine loads THE manifest -- it never discovers a "latest"
model. Activations are an append-only, hash-chained log (`activations.jsonl`):
each record commits to the previous record's hash, so an edit, deletion or
reordering anywhere breaks `verify_chain()`. A manifest is frozen and carries
its own hash.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from apex.research_lab.common import (
    Clock, IntegrityError, JsonlStore, hash_of, to_plain, utc_now,
)

GENESIS = "0" * 64


@dataclass(frozen=True)
class ActiveModelManifest:
    strategy_id: str
    strategy_version: str
    model_version: str
    feature_set_version: str
    dataset_definition: Mapping[str, Any]  # dataset_id + hash, or the full definition
    configuration_version: str
    artifact_hash: str
    activated_at: str

    def manifest_hash(self) -> str:
        return hash_of(self)


@dataclass(frozen=True)
class ActivationRecord:
    seq: int
    activation_id: str
    kind: str  # BASELINE | PROMOTION | ROLLBACK
    manifest: ActiveModelManifest
    manifest_hash: str
    previous_manifest_hash: str | None
    previous_model_version: str | None
    approval: dict
    record_hash: str


class ManifestStore:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    # ------------------------------------------------------------------ writes
    def append_activation(self, kind: str, manifest: ActiveModelManifest, previous_model_version: str | None, approval: dict, activation_id: str) -> ActivationRecord:
        self.verify_chain()
        records = self._records()
        prev_rec_hash = records[-1].record_hash if records else GENESIS
        prev_manifest = None
        for r in reversed(records):
            if r.manifest.strategy_id == manifest.strategy_id:
                prev_manifest = r.manifest_hash
                break
        body = {"seq": len(records) + 1, "activation_id": activation_id, "kind": kind, "manifest": to_plain(manifest), "manifest_hash": manifest.manifest_hash(),
                "previous_manifest_hash": prev_manifest, "previous_model_version": previous_model_version, "approval": to_plain(approval), "prev_record_hash": prev_rec_hash}
        rec_hash = hash_of(body)
        self._store.append({**body, "record_hash": rec_hash})
        return self._records()[-1]

    # ------------------------------------------------------------------ reads
    def _records(self) -> list[ActivationRecord]:
        out = []
        for r in self._store.read_all():
            m = ActiveModelManifest(**r["manifest"])
            out.append(ActivationRecord(r["seq"], r["activation_id"], r["kind"], m, r["manifest_hash"], r["previous_manifest_hash"], r["previous_model_version"],
                                        r["approval"], r["record_hash"]))
        return out

    def verify_chain(self) -> bool:
        prev = GENESIS
        for i, r in enumerate(self._store.read_all()):
            body = {k: v for k, v in r.items() if k != "record_hash"}
            if r["seq"] != i + 1 or body["prev_record_hash"] != prev or hash_of(body) != r["record_hash"]:
                raise IntegrityError(f"activation log tampered or reordered at record {i + 1}")
            if hash_of(ActiveModelManifest(**r["manifest"])) != r["manifest_hash"]:
                raise IntegrityError(f"manifest hash mismatch at record {i + 1}")
            prev = r["record_hash"]
        return True

    def history(self, strategy_id: str) -> list[ActivationRecord]:
        self.verify_chain()
        return [r for r in self._records() if r.manifest.strategy_id == strategy_id]

    def load_active(self, strategy_id: str) -> ActiveModelManifest:
        h = self.history(strategy_id)
        if not h:
            raise IntegrityError(f"no activation recorded for strategy {strategy_id!r}")
        return h[-1].manifest

    def version_at(self, strategy_id: str, timestamp: pd.Timestamp) -> str | None:
        """The model version that was FROZEN_ACTIVE at `timestamp` (None before the first activation)."""
        ts = pd.Timestamp(timestamp)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        found = None
        for r in self.history(strategy_id):
            if pd.Timestamp(r.manifest.activated_at) <= ts:
                found = r.manifest.model_version
        return found


def attribute_trades_to_versions(trades: pd.DataFrame, store: ManifestStore, strategy_id: str, time_col: str = "created_at",
                                 version_col: str = "model_version") -> pd.DataFrame:
    """Adds `active_model_version` (from the activation log, by entry time) and
    `version_matches_record` (does it agree with the model_version the trade
    itself persisted?). Never rewrites the trade rows."""
    out = trades.copy()
    if out.empty:
        out["active_model_version"], out["version_matches_record"] = pd.Series(dtype=object), pd.Series(dtype=bool)
        return out
    ts = pd.to_datetime(out[time_col], utc=True)
    out["active_model_version"] = [store.version_at(strategy_id, t) for t in ts]
    out["version_matches_record"] = out["active_model_version"] == out[version_col]
    return out


# ------------------------------------------------------------------ compatibility verification (spec section 36)
def verify_activation_inputs(manifest: ActiveModelManifest, *, artifacts, versions, features, expected_strategy_id: str, approved_configuration_version: str,
                             feature_set_will_be_activated: bool = False) -> list[str]:
    """Reasons the manifest must be REJECTED (empty list = compatible)."""
    reasons: list[str] = []
    if manifest.strategy_id != expected_strategy_id:
        reasons.append(f"strategy mismatch: manifest {manifest.strategy_id!r} vs expected {expected_strategy_id!r}")
    if not versions.exists(manifest.model_version):
        reasons.append(f"model version {manifest.model_version!r} is not registered")
    else:
        v = versions.get(manifest.model_version)
        if v.artifact_hash != manifest.artifact_hash:
            reasons.append("artifact_hash differs from the registered model version's artifact")
        if v.strategy_id != manifest.strategy_id:
            reasons.append(f"model version belongs to strategy {v.strategy_id!r}, not {manifest.strategy_id!r}")
        if v.feature_set_version != manifest.feature_set_version:
            reasons.append("feature_set_version differs from the registered model version's feature set")
        if v.config_version != manifest.configuration_version:
            reasons.append("configuration_version differs from the registered model version's configuration")
    if manifest.configuration_version != approved_configuration_version:
        reasons.append(f"configuration_version {manifest.configuration_version!r} is not the approved configuration {approved_configuration_version!r}")
    if not artifacts.verify_any(manifest.artifact_hash):
        reasons.append("artifact hash verification failed (missing or corrupt artifact)")
    st = features.status(manifest.feature_set_version)
    if st is None:
        reasons.append(f"feature set {manifest.feature_set_version!r} is not registered")
    elif st != "ACTIVE" and not feature_set_will_be_activated:
        reasons.append(f"feature set {manifest.feature_set_version!r} is {st}; only ACTIVE (promoted) feature sets may be consumed by the active model")
    return reasons


# ------------------------------------------------------------------ paper engine guard
class ManifestGuard:
    """Decides which signal observations the paper engine may consume. Used by
    apex.intraday.portfolio_engine.PortfolioEngine (optional `active_manifest`).
    An observation whose strategy/model version is not the manifest's is rejected,
    so a SHADOW/CANDIDATE/RESEARCH model can never move the paper portfolio."""

    def __init__(self, manifest: ActiveModelManifest) -> None:
        self.manifest = manifest
        self.manifest_hash = manifest.manifest_hash()

    def allows(self, strategy_version: str, model_version: str) -> bool:
        return strategy_version == self.manifest.strategy_version and model_version == self.manifest.model_version

    def reason(self, strategy_version: str, model_version: str) -> str:
        return (f"observation from {strategy_version}/{model_version} is not the FROZEN_ACTIVE "
                f"{self.manifest.strategy_version}/{self.manifest.model_version}")
