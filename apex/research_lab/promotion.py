"""Promotion gate, explicit approval, rollback and baseline activation
(spec sections 23-26, 36, 40).

There is NO automatic promotion: `request_promotion` can only move a SHADOW
model to PROMOTION_PENDING (after every preregistered mandatory check passes);
the final step to FROZEN_ACTIVE happens only inside `approve()` /
`rollback()`, which require a named human approver, re-run the gate, verify the
artifact and configuration compatibility, append a hash-chained activation
record, and only then update the lifecycle. Nothing in the runner, scheduler,
queue or trigger modules calls them (enforced by an AST test).
"""

from __future__ import annotations

from dataclasses import dataclass


from apex.research_lab import run_store as rs
from apex.research_lab.common import (
    ActivationRejected, DecisionState, ModelState, hash_of, to_plain,
)
from apex.research_lab.context import GovernanceContext
from apex.research_lab.lifecycle import ApprovalGrant, is_human_actor
from apex.research_lab.manifest import ActiveModelManifest, verify_activation_inputs


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class GateReport:
    experiment_id: str
    model_version: str
    checks: tuple[GateCheck, ...]
    evaluated_at: str

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def failed(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def report_hash(self) -> str:
        return hash_of([(c.name, c.passed) for c in self.checks])


@dataclass(frozen=True)
class ApprovalEvent:
    candidate_version: str
    previous_active_version: str | None
    experiment_id: str | None
    approval_timestamp: str
    approval_reason: str
    configuration_version: str
    approver: str
    kind: str = "PROMOTION"
    activation_id: str = ""
    # Phase 9 audit trail (hash-linked with the activation record; an AUDIT mechanism, not identity authentication)
    approver_name: str = ""
    candidate_hash: str = ""  # the candidate's artifact hash
    previous_active_hash: str | None = None  # manifest hash of the version being replaced
    new_active_hash: str = ""  # manifest hash of the new active manifest
    code_version: str = ""
    working_tree_clean: bool | None = None
    uncommitted_file_hash: str = ""


# ------------------------------------------------------------------ gate
def evaluate_gate(ctx: GovernanceContext, experiment_id: str, model_version: str) -> GateReport:
    exp = ctx.experiments.get(experiment_id)  # also re-verifies the preregistration hash
    spec = exp.spec
    store = rs.ExperimentRunStore(ctx.runs_dir, experiment_id)
    checks: list[GateCheck] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(GateCheck(name, bool(passed), detail))

    mv = ctx.versions.get(model_version) if ctx.versions.exists(model_version) else None
    leak = store.try_read(rs.STAGE_LEAKAGE)
    dataset = store.try_read(rs.STAGE_DATASET)
    oos = store.try_read(rs.STAGE_OOS)
    robust = store.try_read(rs.STAGE_ROBUSTNESS)
    decision = store.try_read(rs.STAGE_DECISION)
    final_fit = store.try_read(rs.STAGE_FINAL_FIT)
    repro = store.try_read(rs.STAGE_REPRODUCIBILITY)
    acc = spec.acceptance

    add("reproducible", bool(repro and repro.get("verdict") == "REPRODUCIBLE" and repro.get("result_hash") == ctx.experiments.result_hash(experiment_id)),
        f"verdict={repro.get('verdict') if repro else 'not verified'}")
    add("no_leakage", bool(leak and leak.get("passed") is True), f"leakage check {'passed' if leak and leak.get('passed') else 'failed or missing'}")
    add("valid_data", bool(dataset and not dataset.get("validation_errors")), "dataset built through the validated loader" if dataset else "no dataset stage")
    n_oos = (oos or {}).get("challenger", {}).get("n_obs", 0) if oos else 0
    add("oos_evaluation_complete", bool(oos and n_oos >= acc.min_oos_observations), f"{n_oos} OOS observations (need >= {acc.min_oos_observations})")
    suff = (decision or {}).get("sufficiency", {})
    add("minimum_observations", bool(suff.get("ok")), f"sufficiency: {suff}" if suff else "no decision stage")
    needed = {"cost_sensitivity", "placebo", "distribution", "concentration"}
    have = {k for k, v in (robust or {}).items() if isinstance(v, dict) and v.get("status") == "OK"}
    add("robustness_complete", bool(robust) and needed <= have, f"completed: {sorted(have)}")
    add("cost_model_applied", bool(robust and (robust.get("cost_sensitivity") or {}).get("status") == "OK") and spec.challenger.cost_bps >= 0,
        f"cost_bps={spec.challenger.cost_bps} applied and sensitivity grid computed")
    report_text = store.read_text("report.md")
    rep_stage = store.try_read(rs.STAGE_REPORT)
    add("research_report_generated", bool(report_text and rep_stage and hash_of(report_text) == rep_stage.get("report_text_hash")), "report present and matches its recorded hash")
    art_ok = bool(mv and final_fit and mv.artifact_hash == final_fit.get("challenger_bundle_hash") and ctx.artifacts.verify_bundle(mv.artifact_hash))
    add("artifact_hash_verified", art_ok, "bundle exists, verifies, and equals the registered version's artifact" if art_ok else "artifact missing, corrupt or not the registered one")
    dec = DecisionState(decision["decision"]) if decision else None
    add("decision_acceptable", dec in spec.promotion.allowed_decisions, f"decision={dec.value if dec else None}; allowed={[d.value for d in spec.promotion.allowed_decisions]}")
    n_shadow = ctx.shadow.observation_count(model_version)
    add("shadow_period_complete", n_shadow >= spec.promotion.min_shadow_observations, f"{n_shadow} shadow observations (need >= {spec.promotion.min_shadow_observations})")

    required = set(spec.promotion.required_checks)
    unknown = required - {c.name for c in checks}
    if unknown:  # a preregistered requirement this gate cannot evaluate must fail closed, not vanish
        for name in sorted(unknown):
            checks.append(GateCheck(name, False, "unknown mandatory check (cannot be evaluated)"))
    kept = tuple(c for c in checks if c.name in required)
    return GateReport(experiment_id, model_version, kept, ctx.clock().isoformat())


def request_promotion(ctx: GovernanceContext, experiment_id: str, model_version: str, requested_by: str) -> GateReport:
    """SHADOW -> PROMOTION_PENDING, only if every preregistered mandatory check passes. NOT an activation."""
    report = evaluate_gate(ctx, experiment_id, model_version)
    if not report.passed:
        raise ActivationRejected(f"promotion gate failed: {report.failed()}")
    ctx.versions.transition(model_version, ModelState.PROMOTION_PENDING, requested_by, "promotion gate passed", {"gate": report.report_hash(), "experiment_id": experiment_id})
    return report


def reject_candidate(ctx: GovernanceContext, model_version: str, actor: str, reason: str) -> None:
    ctx.versions.transition(model_version, ModelState.REJECTED, actor, reason)


# ------------------------------------------------------------------ activation
def _new_activation_id(ctx: GovernanceContext, model_version: str, kind: str) -> str:
    n = len(ctx.manifests._records()) + 1
    return f"ACT-{n:04d}-{hash_of([model_version, kind, n])[:8]}"


def _require_clean_tree(ctx: GovernanceContext, what: str):
    """Activating a paper version needs a clean working tree unless `ctx.allow_dirty_activation` is set explicitly."""
    st = ctx.repo_state_provider()
    if not st.working_tree_clean and not ctx.allow_dirty_activation:
        raise ActivationRejected(f"{what} blocked: the working tree is not clean (uncommitted_file_hash {st.uncommitted_file_hash[:12]}, {st.dirty_file_count} changed file(s)); "
                                 "commit first, or set allow_dirty_activation explicitly")
    return st


def _previous_manifest_hash(ctx: GovernanceContext, strategy_id: str) -> str | None:
    h = ctx.manifests.history(strategy_id)
    return h[-1].manifest_hash if h else None


def _audit_fields(ctx: GovernanceContext, manifest: ActiveModelManifest, strategy_id: str, candidate_hash: str, st) -> dict:
    return {"approver_name": "", "candidate_hash": candidate_hash, "previous_active_hash": _previous_manifest_hash(ctx, strategy_id),
            "new_active_hash": manifest.manifest_hash(), "code_version": st.git_commit, "working_tree_clean": st.working_tree_clean,
            "uncommitted_file_hash": st.uncommitted_file_hash}


def _dataset_ref(ctx: GovernanceContext, dataset_id: str) -> dict:
    return {"dataset_id": dataset_id, "hash": ctx.datasets.get_hash(dataset_id)}


def approve(ctx: GovernanceContext, model_version: str, approver: str, reason: str, configuration_version: str, strategy_version: str,
            experiment_id: str) -> ApprovalEvent:
    """The ONLY path from PROMOTION_PENDING to FROZEN_ACTIVE."""
    if not is_human_actor(approver):
        raise ActivationRejected(f"approver {approver!r} is not an explicit human approver; automated actors cannot approve")
    if not reason.strip():
        raise ActivationRejected("an approval reason is required")
    v = ctx.versions.get(model_version)
    if v.state != ModelState.PROMOTION_PENDING:
        raise ActivationRejected(f"{model_version} is {v.state.value}; only PROMOTION_PENDING candidates can be approved")
    if v.experiment_id != experiment_id:
        raise ActivationRejected(f"{model_version} was derived from {v.experiment_id}, not {experiment_id}")
    report = evaluate_gate(ctx, experiment_id, model_version)  # re-verified at approval time, not trusted from earlier
    if not report.passed:
        raise ActivationRejected(f"promotion gate no longer passes: {report.failed()}")
    exp = ctx.experiments.get(experiment_id)
    st = _require_clean_tree(ctx, "approval")
    previous = ctx.versions.active_version(v.strategy_id)
    manifest = ActiveModelManifest(
        strategy_id=v.strategy_id, strategy_version=strategy_version, model_version=model_version, feature_set_version=v.feature_set_version,
        dataset_definition=_dataset_ref(ctx, exp.spec.dataset.dataset_id), configuration_version=configuration_version, artifact_hash=v.artifact_hash,
        activated_at=ctx.clock().isoformat(),
    )
    reasons = verify_activation_inputs(manifest, artifacts=ctx.artifacts, versions=ctx.versions, features=ctx.features, expected_strategy_id=v.strategy_id,
                                       approved_configuration_version=exp.spec.config_version, feature_set_will_be_activated=True)
    if reasons:
        raise ActivationRejected("activation refused: " + "; ".join(reasons))
    aid = _new_activation_id(ctx, model_version, "PROMOTION")
    audit = _audit_fields(ctx, manifest, v.strategy_id, v.artifact_hash, st)
    event = ApprovalEvent(model_version, previous.model_version if previous else None, experiment_id, manifest.activated_at, reason, configuration_version,
                          approver, "PROMOTION", aid, **{**audit, "approver_name": approver})
    ctx.manifests.append_activation("PROMOTION", manifest, event.previous_active_version, to_plain(event), aid)  # the durable decision is recorded first
    reconcile_lifecycle(ctx, v.strategy_id)
    return event


def rollback(ctx: GovernanceContext, strategy_id: str, to_version: str, approver: str, reason: str, configuration_version: str) -> ApprovalEvent:
    """Explicit rollback to a previously FROZEN_ACTIVE version: a NEW activation event; history is preserved."""
    if not is_human_actor(approver):
        raise ActivationRejected(f"approver {approver!r} is not an explicit human approver")
    if not reason.strip():
        raise ActivationRejected("a rollback reason is required")
    target = ctx.versions.get(to_version)
    if target.strategy_id != strategy_id:
        raise ActivationRejected(f"{to_version} belongs to {target.strategy_id}, not {strategy_id}")
    if target.state != ModelState.SUPERSEDED or not target.was_ever(ModelState.FROZEN_ACTIVE):
        raise ActivationRejected(f"{to_version} is {target.state.value}; only a previously FROZEN_ACTIVE (now SUPERSEDED) version can be rolled back to")
    original = next((r.manifest for r in reversed(ctx.manifests.history(strategy_id)) if r.manifest.model_version == to_version), None)
    if original is None:
        raise ActivationRejected(f"no recorded manifest for {to_version}")
    st = _require_clean_tree(ctx, "rollback")
    previous = ctx.versions.active_version(strategy_id)
    manifest = ActiveModelManifest(**{**{k: getattr(original, k) for k in original.__dataclass_fields__}, "configuration_version": configuration_version,
                                       "activated_at": ctx.clock().isoformat()})
    reasons = verify_activation_inputs(manifest, artifacts=ctx.artifacts, versions=ctx.versions, features=ctx.features, expected_strategy_id=strategy_id,
                                       approved_configuration_version=target.config_version)
    if reasons:
        raise ActivationRejected("rollback refused: " + "; ".join(reasons))
    aid = _new_activation_id(ctx, to_version, "ROLLBACK")
    audit = _audit_fields(ctx, manifest, strategy_id, target.artifact_hash, st)
    event = ApprovalEvent(to_version, previous.model_version if previous else None, target.experiment_id, manifest.activated_at, reason, configuration_version,
                          approver, "ROLLBACK", aid, **{**audit, "approver_name": approver})
    ctx.manifests.append_activation("ROLLBACK", manifest, event.previous_active_version, to_plain(event), aid)
    reconcile_lifecycle(ctx, strategy_id)
    return event


def bootstrap_baseline(ctx: GovernanceContext, strategy_id: str, strategy_version: str, model_version: str, feature_set_version: str, dataset_id: str,
                       configuration_version: str, frozen_config: dict, approver: str, reason: str, model_id: str | None = None,
                       provenance: dict | None = None) -> ApprovalEvent:
    """Registers the ALREADY-FROZEN production strategy (e.g. APEX-V1) as the first FROZEN_ACTIVE version. V1 refits daily, so it
    has no fitted artifact: its frozen CONFIGURATION is stored content-addressed and that hash is the version's artifact_hash
    (verifiable, and a valid rollback target)."""
    artifact_hash = ctx.artifacts.save_config(frozen_config)
    if not is_human_actor(approver):
        raise ActivationRejected("baseline activation needs a named human approver")
    if ctx.versions.active_version(strategy_id) is not None:
        raise ActivationRejected(f"{strategy_id} already has a FROZEN_ACTIVE version")
    st = _require_clean_tree(ctx, "baseline registration")
    if not ctx.versions.exists(model_version):
        ctx.versions.create(model_version, strategy_id, model_id or model_version, feature_set_version, artifact_hash, configuration_version)
    manifest = ActiveModelManifest(strategy_id, strategy_version, model_version, feature_set_version, _dataset_ref(ctx, dataset_id), configuration_version,
                                   artifact_hash, ctx.clock().isoformat())
    aid = _new_activation_id(ctx, model_version, "BASELINE")
    audit = _audit_fields(ctx, manifest, strategy_id, artifact_hash, st)
    event = ApprovalEvent(model_version, None, None, manifest.activated_at, reason, configuration_version, approver, "BASELINE", aid,
                          **{**audit, "approver_name": approver})
    ctx.manifests.append_activation("BASELINE", manifest, None, {**to_plain(event), "provenance": to_plain(provenance or {})}, aid)
    reconcile_lifecycle(ctx, strategy_id)
    return event


def reconcile_lifecycle(ctx: GovernanceContext, strategy_id: str) -> list[str]:
    """Brings the lifecycle registry in line with the (authoritative) activation log. Idempotent and restart-safe: if a
    crash happened between recording the activation and updating lifecycle states, running this completes it."""
    actions: list[str] = []
    hist = ctx.manifests.history(strategy_id)
    if not hist:
        return actions
    last = hist[-1]
    target = last.manifest.model_version
    grant = ApprovalGrant(kind=last.kind, model_version=target, approver=last.approval["approver"], reason=last.approval["approval_reason"], activation_id=last.activation_id)
    current = ctx.versions.active_version(strategy_id)
    if current is not None and current.model_version != target:
        ctx.versions._supersede(current.model_version, grant.approver, f"superseded by {target} ({last.kind})", grant)
        actions.append(f"superseded {current.model_version}")
    tv = ctx.versions.get(target)
    if tv.state != ModelState.FROZEN_ACTIVE:
        ctx.versions._activate(target, grant)
        actions.append(f"activated {target}")
    if last.kind == "PROMOTION" and ctx.features.status(last.manifest.feature_set_version) != "ACTIVE":
        ctx.features.mark_active(last.manifest.feature_set_version, last.activation_id)
        actions.append(f"feature set {last.manifest.feature_set_version} marked ACTIVE")
    return actions
