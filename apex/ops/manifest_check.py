"""Active-manifest verification (Phase 9, sections 3 and 5) -- run at startup, at model load, at configuration load and on
every paper-session restart. ANY failed check means the paper engine does not start (fail closed): there is no fallback to a
'latest' model. A failure produces a structured integrity event (audit MANIFEST_FAILURE + health active_manifest FAILED).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from apex.ops.audit import AuditEventType
from apex.ops.config_registry import ConfigError
from apex.ops.context import OpsContext, SYSTEM_VERSION
from apex.research_lab.common import IntegrityError, ModelState
from apex.research_lab.manifest import ActivationRecord, ActiveModelManifest

MANIFEST_FIELDS = {"strategy_id", "strategy_version", "model_version", "feature_set_version", "dataset_definition", "configuration_version", "artifact_hash", "activated_at"}
KNOWN_ACTIVATION_KINDS = {"BASELINE", "PROMOTION", "ROLLBACK"}


class ManifestVerificationError(RuntimeError):
    """The active manifest is missing, invalid, inconsistent or unverifiable. Paper trading must not start."""

    def __init__(self, failures: list[str]) -> None:
        super().__init__("active manifest verification failed: " + "; ".join(failures))
        self.failures = failures


@dataclass
class ManifestVerification:
    ok: bool
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    manifest: ActiveModelManifest | None = None
    record: ActivationRecord | None = None

    @property
    def failures(self) -> list[str]:
        return [f"{n}: {d}" for n, ok, d in self.checks if not ok]


def verify_active_manifest(ops: OpsContext, strategy_id: str) -> ManifestVerification:
    """Pure verification (no side effects)."""
    gov = ops.gov
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> bool:
        checks.append((name, bool(ok), detail))
        return bool(ok)

    try:
        gov.manifests.verify_chain()
        add("activation_log_chain", True)
        history = gov.manifests.history(strategy_id)
    except IntegrityError as exc:
        add("activation_log_chain", False, str(exc))
        return ManifestVerification(False, checks)
    if not add("manifest_present", bool(history), f"no activation recorded for {strategy_id!r}" if not history else ""):
        return ManifestVerification(False, checks)
    rec = history[-1]
    m = rec.manifest
    add("manifest_hash", m.manifest_hash() == rec.manifest_hash, "manifest content does not match its recorded hash")
    add("schema", set(m.__dataclass_fields__) == MANIFEST_FIELDS and rec.kind in KNOWN_ACTIVATION_KINDS, f"fields {sorted(m.__dataclass_fields__)}, kind {rec.kind!r}")

    versions = gov.versions
    if not add("model_registered", versions.exists(m.model_version), f"model version {m.model_version!r} is not registered"):
        return ManifestVerification(False, checks, m, rec)
    v = versions.get(m.model_version)
    add("model_state", v.state == ModelState.FROZEN_ACTIVE, f"{m.model_version} is {v.state.value}, not FROZEN_ACTIVE")
    try:
        active = versions.active_version(strategy_id)
        add("single_active_version", active is not None and active.model_version == m.model_version,
            f"lifecycle registry's active version is {active.model_version if active else None!r}, manifest says {m.model_version!r}")
    except IntegrityError as exc:
        add("single_active_version", False, str(exc))
    add("strategy_compatibility", v.strategy_id == m.strategy_id == strategy_id, f"registered {v.strategy_id!r}, manifest {m.strategy_id!r}, expected {strategy_id!r}")
    add("artifact_hash", v.artifact_hash == m.artifact_hash and gov.artifacts.verify_any(m.artifact_hash),
        "artifact missing/corrupt or different from the registered version's artifact")
    if gov.artifacts.verify_bundle(m.artifact_hash):  # a promoted candidate: every member must load (whitelisted families only)
        try:
            gov.artifacts.load_bundle(m.artifact_hash)
            add("model_loadable", True)
        except Exception as exc:
            add("model_loadable", False, f"{type(exc).__name__}: {exc}")
    fs = gov.features.status(m.feature_set_version)
    add("feature_compatibility", v.feature_set_version == m.feature_set_version and fs == "ACTIVE", f"feature set {m.feature_set_version!r} is {fs}; the registered model uses {v.feature_set_version!r}")
    try:
        cfg = ops.configs.get(m.configuration_version)
        add("configuration_registered", True)
        add("configuration_compatibility", v.config_version == m.configuration_version, f"model was registered under {v.config_version!r}")
        add("configuration_strategy_section", cfg.sections["strategy"].get("strategy_version") == m.strategy_version,
            f"configuration says strategy_version {cfg.sections['strategy'].get('strategy_version')!r}, manifest {m.strategy_version!r}")
    except (ConfigError, IntegrityError) as exc:
        add("configuration_registered", False, str(exc))
    ref = m.dataset_definition or {}
    add("dataset_reference", not ref.get("dataset_id") or gov.datasets.get_hash(ref["dataset_id"]) == ref.get("hash"), "dataset reference does not match the dataset registry")
    return ManifestVerification(all(ok for _, ok, _ in checks), checks, m, rec)


def load_and_verify_manifest(ops: OpsContext, strategy_id: str, context: str = "startup") -> ActiveModelManifest:
    """Verify, record the outcome (audit + health), and raise `ManifestVerificationError` on any failure."""
    res = verify_active_manifest(ops, strategy_id)
    ids = {"strategy_id": strategy_id, "context": context, "manifest_hash": res.record.manifest_hash if res.record else None,
           "model_version": res.manifest.model_version if res.manifest else None}
    if not res.ok:
        ops.audit.record(AuditEventType.MANIFEST_FAILURE, "active_manifest", SYSTEM_VERSION, ids, {"failed_checks": res.failures}, severity="ERROR")
        ops.health.report_error("active_manifest", "; ".join(res.failures)[:500])
        raise ManifestVerificationError(res.failures)
    assert res.manifest is not None
    ops.audit.record(AuditEventType.MANIFEST_LOAD, "active_manifest", SYSTEM_VERSION, ids, {"checks": len(res.checks), "kind": res.record.kind if res.record else None})
    ops.health.report_success("active_manifest")
    return res.manifest
