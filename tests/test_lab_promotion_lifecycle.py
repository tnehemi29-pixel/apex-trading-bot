"""Model lifecycle, promotion gate, explicit approval, activation manifest, rollback
(spec sections 2, 23-26, 36, 37 'Promotion')."""

import json

import pandas as pd
import pytest

from apex.research_lab import promotion as pm
from apex.research_lab import run_store as rs
from apex.research_lab.common import (
    ActivationRejected, DecisionState, IllegalTransition, IntegrityError, ModelState,
)
from apex.research_lab.lifecycle import is_human_actor
from apex.research_lab.manifest import ActiveModelManifest, ManifestGuard, attribute_trades_to_versions, verify_activation_inputs
from apex.research_lab.reproducibility import check_reproducibility
from tests.lab_fixtures import bootstrap_v1, make_ctx, make_spec, run_experiment, setup_lab, supported_spec
from tests.lab_flow import feed_shadow, start_shadow, supported_run, to_pending

S = ModelState


def _create(ctx, v="m1", strategy="S", **kw):
    return ctx.versions.create(v, strategy, f"id-{v}", kw.pop("fs", "V1-CLOSE-ONLY"), kw.pop("art", "a" * 64), kw.pop("cfg", "cfg-1"), **kw)


# ------------------------------------------------------------------ lifecycle
def test_all_ten_states_exist_and_the_happy_path_is_allowed(tmp_path):
    assert {s.value for s in S} == {"RESEARCH", "CANDIDATE", "VALIDATED", "SHADOW", "PROMOTION_PENDING", "FROZEN_ACTIVE", "REJECTED", "INVALID", "FAILED_VALIDATION", "SUPERSEDED"}
    ctx = make_ctx(tmp_path)
    _create(ctx)
    for to in (S.CANDIDATE, S.VALIDATED, S.SHADOW, S.PROMOTION_PENDING):
        assert ctx.versions.transition("m1", to, "alice", "why").state == to


@pytest.mark.parametrize("frm,to", [
    (S.RESEARCH, S.VALIDATED), (S.RESEARCH, S.SHADOW), (S.CANDIDATE, S.SHADOW), (S.VALIDATED, S.PROMOTION_PENDING), (S.CANDIDATE, S.PROMOTION_PENDING),
    (S.SHADOW, S.VALIDATED), (S.REJECTED, S.CANDIDATE), (S.INVALID, S.CANDIDATE), (S.FAILED_VALIDATION, S.VALIDATED), (S.SUPERSEDED, S.SHADOW),
])
def test_illegal_transitions_are_refused(tmp_path, frm, to):
    from apex.research_lab.lifecycle import _ALLOWED
    assert to not in _ALLOWED[frm]
    ctx = make_ctx(tmp_path)
    _create(ctx)
    path = {S.RESEARCH: [], S.CANDIDATE: [S.CANDIDATE], S.VALIDATED: [S.CANDIDATE, S.VALIDATED], S.SHADOW: [S.CANDIDATE, S.VALIDATED, S.SHADOW],
            S.REJECTED: [S.REJECTED], S.INVALID: [S.INVALID], S.FAILED_VALIDATION: [S.CANDIDATE, S.FAILED_VALIDATION], S.SUPERSEDED: [S.CANDIDATE, S.VALIDATED, S.SUPERSEDED]}[frm]
    for s in path:
        ctx.versions.transition("m1", s, "alice", "step")
    with pytest.raises(IllegalTransition):
        ctx.versions.transition("m1", to, "alice", "no")


def test_frozen_active_cannot_be_entered_through_a_plain_transition(tmp_path):
    ctx = make_ctx(tmp_path)
    _create(ctx)
    for s in (S.CANDIDATE, S.VALIDATED, S.SHADOW, S.PROMOTION_PENDING):
        ctx.versions.transition("m1", s, "alice", "x")
    with pytest.raises(IllegalTransition, match="explicit approval"):
        ctx.versions.transition("m1", S.FROZEN_ACTIVE, "alice", "sneaky")
    assert ctx.versions.get("m1").state == S.PROMOTION_PENDING and ctx.versions.active_version("S") is None


def test_transitions_need_an_actor_and_reason_and_versions_are_immutable(tmp_path):
    ctx = make_ctx(tmp_path)
    _create(ctx)
    with pytest.raises(IllegalTransition):
        ctx.versions.transition("m1", S.CANDIDATE, "", "why")
    with pytest.raises(IllegalTransition):
        ctx.versions.transition("m1", S.CANDIDATE, "alice", " ")
    with pytest.raises(IntegrityError, match="already exists"):
        _create(ctx)


def test_lineage_fields_are_stored(tmp_path):
    ctx = make_ctx(tmp_path)
    _create(ctx, "m1")
    v = _create(ctx, "m2", parent_version="m1", experiment_id="EXP-1", derived_from="m1", supersedes="m0")
    assert (v.parent_version, v.experiment_id, v.derived_from, v.supersedes) == ("m1", "EXP-1", "m1", "m0")


def test_human_actor_detection():
    assert is_human_actor("nehemiah") and not any(is_human_actor(a) for a in ("", "system", "research_runner", "SCHEDULER", "auto", "bot "[:0]))


# ------------------------------------------------------------------ baseline + active manifest
def test_baseline_activation_creates_the_first_immutable_manifest(tmp_path):
    ctx = setup_lab(tmp_path)
    ev = bootstrap_v1(ctx)
    m = ctx.manifests.load_active("APEX-V1")
    assert ev.kind == "BASELINE" and m.model_version == "v1-model" and m.strategy_version == "APEX-V1" and m.feature_set_version == "V1-CLOSE-ONLY"
    assert m.configuration_version == "cfg-1" and m.dataset_definition["dataset_id"] == "DS-TEST-1" and m.activated_at and len(m.artifact_hash) == 64
    assert ctx.versions.active_version("APEX-V1").model_version == "v1-model" and ctx.versions.get("v1-model").state == S.FROZEN_ACTIVE
    with pytest.raises(Exception):
        m.model_version = "other"  # type: ignore[misc]
    with pytest.raises(ActivationRejected):
        bootstrap_v1(ctx)  # already has an active version
    with pytest.raises(ActivationRejected):
        pm.bootstrap_baseline(make_ctx(tmp_path / "x"), "S", "S", "m", "F", "D", "c", {"k": 1}, "system", "r")


def test_manifest_has_every_required_field():
    assert set(ActiveModelManifest.__dataclass_fields__) == {"strategy_id", "strategy_version", "model_version", "feature_set_version", "dataset_definition", "configuration_version",
                                                             "artifact_hash", "activated_at"}


def test_activation_log_is_hash_chained_and_tamper_evident(tmp_path):
    ctx = setup_lab(tmp_path)
    bootstrap_v1(ctx)
    assert ctx.manifests.verify_chain()
    path = tmp_path / "lab" / "activations.jsonl"
    rec = json.loads(path.read_text().splitlines()[0])
    rec["manifest"]["model_version"] = "evil"
    path.write_text(json.dumps(rec) + "\n")
    with pytest.raises(IntegrityError):
        ctx.manifests.load_active("APEX-V1")


def test_paper_engine_guard_accepts_only_the_frozen_active_versions(tmp_path):
    ctx = setup_lab(tmp_path)
    bootstrap_v1(ctx)
    g = ManifestGuard(ctx.manifests.load_active("APEX-V1"))
    assert g.allows("APEX-V1", "v1-model") and not g.allows("APEX-V1", "cand-1") and not g.allows("APEX-V2", "v1-model") and "not the FROZEN_ACTIVE" in g.reason("APEX-V1", "cand-1")


# ------------------------------------------------------------------ promotion gate
def _gate(ctx, exp):
    return pm.evaluate_gate(ctx, exp.experiment_id, exp.spec.candidate_model_version)


def test_gate_lists_every_preregistered_mandatory_check(tmp_path):
    ctx, exp, runner, out, src = supported_run(tmp_path)
    report = _gate(ctx, exp)
    assert {c.name for c in report.checks} == set(exp.spec.promotion.required_checks)
    assert set(report.failed()) == {"reproducible", "shadow_period_complete"}  # everything computed by the run itself already passes
    assert not report.passed


def test_candidate_cannot_reach_promotion_pending_without_the_gate(tmp_path):
    ctx, exp, runner, out, src = supported_run(tmp_path)
    start_shadow(ctx, exp)
    with pytest.raises(ActivationRejected, match="reproducible"):
        pm.request_promotion(ctx, exp.experiment_id, exp.spec.candidate_model_version, "gate-bot")
    assert ctx.versions.get(exp.spec.candidate_model_version).state == S.SHADOW


def test_gate_passes_after_reproducibility_and_the_shadow_period(tmp_path):
    ctx, exp, runner, out, src = supported_run(tmp_path)
    assert check_reproducibility(runner, exp.experiment_id).verdict == "REPRODUCIBLE"
    start_shadow(ctx, exp)
    feed_shadow(ctx, exp, runner, src, n=4)
    r = _gate(ctx, exp)
    assert r.passed and r.failed() == []
    assert pm.request_promotion(ctx, exp.experiment_id, exp.spec.candidate_model_version, "gate-bot").passed
    assert ctx.versions.get(exp.spec.candidate_model_version).state == S.PROMOTION_PENDING


def test_failed_validation_candidates_cannot_be_promoted(tmp_path):
    ctx = setup_lab(tmp_path)
    bootstrap_v1(ctx)
    exp, runner, out = run_experiment(ctx, make_spec(), __import__("tests.lab_fixtures", fromlist=["make_source"]).make_source())
    assert out.decision == DecisionState.REJECTED and ctx.versions.get("cand-momentum-1").state == S.FAILED_VALIDATION
    with pytest.raises(IllegalTransition):
        ctx.versions.transition("cand-momentum-1", S.SHADOW, "alice", "try anyway")
    r = pm.evaluate_gate(ctx, exp.experiment_id, "cand-momentum-1")
    assert "decision_acceptable" in r.failed() and not r.passed


@pytest.mark.parametrize("breaker,failing", [
    ("corrupt_artifact", "artifact_hash_verified"), ("edit_report", "research_report_generated"), ("drop_shadow", "shadow_period_complete"),
    ("tamper_leakage", "no_leakage"), ("no_repro", "reproducible"), ("tamper_robustness", "robustness_complete"),
])
def test_each_mandatory_check_fails_independently(tmp_path, breaker, failing):
    ctx, exp, runner, out, src = supported_run(tmp_path)
    check_reproducibility(runner, exp.experiment_id)
    start_shadow(ctx, exp)
    feed_shadow(ctx, exp, runner, src, n=4)
    assert _gate(ctx, exp).passed
    store = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id)
    if breaker == "corrupt_artifact":
        p = ctx.artifacts.path_for(ctx.versions.get(exp.spec.candidate_model_version).artifact_hash)
        p.write_text(p.read_text() + " ")
    elif breaker == "edit_report":
        (store.dir / "report.md").write_text(store.read_text("report.md") + "\nEdited after the fact.")  # tampering directly on disk (the API refuses edits)
    elif breaker == "drop_shadow":
        (tmp_path / "lab" / "shadow" / "shadow_records.jsonl").write_text("")
    elif breaker == "tamper_leakage":
        (store.dir / f"{rs.STAGE_LEAKAGE}.json").write_text((store.dir / f"{rs.STAGE_LEAKAGE}.json").read_text().replace("true", "false", 1))
    elif breaker == "no_repro":
        (store.dir / f"{rs.STAGE_REPRODUCIBILITY}.json").unlink()
    elif breaker == "tamper_robustness":
        (store.dir / f"{rs.STAGE_ROBUSTNESS}.json").write_text("{}")
    r = _gate(ctx, exp)
    assert failing in r.failed() and not r.passed


def test_unknown_mandatory_check_fails_closed(tmp_path):
    from apex.research_lab.spec import PromotionRequirements
    ctx, exp, runner, out, src = supported_run(tmp_path, spec=supported_spec(promotion=PromotionRequirements(required_checks=("reproducible", "vibes_check"))))
    r = _gate(ctx, exp)
    assert [c for c in r.checks if c.name == "vibes_check"][0].passed is False and "cannot be evaluated" in [c for c in r.checks if c.name == "vibes_check"][0].detail


# ------------------------------------------------------------------ explicit approval
def test_approval_is_the_only_way_to_activate_and_records_everything(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    assert ctx.manifests.load_active("APEX-V1").model_version == "v1-model"  # nothing changed while pending
    assert ctx.versions.active_version("APEX-V1").model_version == "v1-model"
    ev = pm.approve(ctx, cand, "nehemiah", "candidate met every preregistered criterion", "cfg-1", "APEX-V2", exp.experiment_id)
    assert (ev.candidate_version, ev.previous_active_version, ev.experiment_id, ev.approval_reason, ev.configuration_version) == (cand, "v1-model", exp.experiment_id,
                                                                                                                                 "candidate met every preregistered criterion", "cfg-1")
    assert pd.Timestamp(ev.approval_timestamp).tzinfo is not None and ev.approver == "nehemiah" and ev.kind == "PROMOTION"
    m = ctx.manifests.load_active("APEX-V1")
    assert m.model_version == cand and m.strategy_version == "APEX-V2" and m.artifact_hash == ctx.versions.get(cand).artifact_hash
    assert ctx.versions.get(cand).state == S.FROZEN_ACTIVE and ctx.versions.get("v1-model").state == S.SUPERSEDED
    assert ctx.versions.active_version("APEX-V1").model_version == cand
    assert ctx.features.status(exp.spec.challenger.feature_set.feature_set_version) == "ACTIVE"


@pytest.mark.parametrize("who", ["system", "research_runner", "scheduler", "auto", "", "  "])
def test_automated_actors_cannot_approve(tmp_path, who):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    with pytest.raises(ActivationRejected, match="human"):
        pm.approve(ctx, exp.spec.candidate_model_version, who, "because", "cfg-1", "APEX-V2", exp.experiment_id)
    assert ctx.versions.get(exp.spec.candidate_model_version).state == S.PROMOTION_PENDING and ctx.manifests.load_active("APEX-V1").model_version == "v1-model"


def test_approval_requires_a_reason_a_pending_candidate_and_the_right_experiment(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    with pytest.raises(ActivationRejected, match="reason"):
        pm.approve(ctx, cand, "nehemiah", "  ", "cfg-1", "APEX-V2", exp.experiment_id)
    with pytest.raises(ActivationRejected, match="derived from"):
        pm.approve(ctx, cand, "nehemiah", "ok", "cfg-1", "APEX-V2", "EXP-other")
    pm.approve(ctx, cand, "nehemiah", "ok", "cfg-1", "APEX-V2", exp.experiment_id)
    with pytest.raises(ActivationRejected, match="PROMOTION_PENDING"):
        pm.approve(ctx, cand, "nehemiah", "again", "cfg-1", "APEX-V2", exp.experiment_id)


def test_approval_rechecks_the_gate_at_approval_time(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    p = ctx.artifacts.path_for(ctx.versions.get(exp.spec.candidate_model_version).artifact_hash)
    p.write_text(p.read_text() + " ")  # artifact corrupted while the candidate waited for approval
    with pytest.raises(ActivationRejected, match="no longer passes"):
        pm.approve(ctx, exp.spec.candidate_model_version, "nehemiah", "ok", "cfg-1", "APEX-V2", exp.experiment_id)
    assert ctx.manifests.load_active("APEX-V1").model_version == "v1-model"


def test_configuration_mismatch_is_rejected_on_activation(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    with pytest.raises(ActivationRejected, match="configuration_version"):
        pm.approve(ctx, exp.spec.candidate_model_version, "nehemiah", "ok", "cfg-OTHER", "APEX-V2", exp.experiment_id)


def test_verify_activation_inputs_reports_every_mismatch(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    v = ctx.versions.get(exp.spec.candidate_model_version)
    good = ActiveModelManifest("APEX-V1", "APEX-V2", v.model_version, v.feature_set_version, {}, "cfg-1", v.artifact_hash, "2024-01-01T00:00:00+00:00")
    kw = dict(artifacts=ctx.artifacts, versions=ctx.versions, features=ctx.features, expected_strategy_id="APEX-V1", approved_configuration_version="cfg-1",
              feature_set_will_be_activated=True)
    assert verify_activation_inputs(good, **kw) == []
    for over, needle in (({"artifact_hash": "f" * 64}, "artifact_hash"), ({"strategy_id": "OTHER"}, "strategy mismatch"), ({"model_version": "ghost"}, "not registered"),
                         ({"feature_set_version": "F-none"}, "feature"), ({"configuration_version": "cfg-9"}, "configuration")):
        m = ActiveModelManifest(**{**good.__dict__, **over})
        assert any(needle in r for r in verify_activation_inputs(m, **kw)), over
    from apex.research_lab.spec import FeatureSetSpec
    ctx.features.register(FeatureSetSpec("F-new", ("rsi_14",)))  # registered but never promoted
    research_only = ActiveModelManifest(**{**good.__dict__, "feature_set_version": "F-new"})
    assert any("RESEARCH_ONLY" in r and "only ACTIVE" in r for r in verify_activation_inputs(research_only, **dict(kw, feature_set_will_be_activated=False)))
    assert not any("RESEARCH_ONLY" in r for r in verify_activation_inputs(research_only, **kw))  # unless the same approval activates it


def test_crash_between_activation_record_and_lifecycle_update_is_repaired(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    v = ctx.versions.get(cand)
    m = ActiveModelManifest("APEX-V1", "APEX-V2", cand, v.feature_set_version, {}, "cfg-1", v.artifact_hash, ctx.clock().isoformat())
    ctx.manifests.append_activation("PROMOTION", m, "v1-model", {"approver": "nehemiah", "approval_reason": "x", "candidate_version": cand}, "ACT-CRASH")
    assert ctx.versions.get(cand).state == S.PROMOTION_PENDING  # process died here: log says active, lifecycle disagrees
    actions = pm.reconcile_lifecycle(ctx, "APEX-V1")
    assert actions and ctx.versions.get(cand).state == S.FROZEN_ACTIVE and ctx.versions.get("v1-model").state == S.SUPERSEDED
    assert pm.reconcile_lifecycle(ctx, "APEX-V1") == []  # idempotent


# ------------------------------------------------------------------ rollback + version attribution
def test_rollback_creates_a_new_activation_and_preserves_history(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    pm.approve(ctx, cand, "nehemiah", "promote", "cfg-1", "APEX-V2", exp.experiment_id)
    n_before = len(ctx.manifests.history("APEX-V1"))
    ev = pm.rollback(ctx, "APEX-V1", "v1-model", "nehemiah", "shadow-to-paper divergence observed", "cfg-1")
    hist = ctx.manifests.history("APEX-V1")
    assert ev.kind == "ROLLBACK" and len(hist) == n_before + 1 and [h.kind for h in hist] == ["BASELINE", "PROMOTION", "ROLLBACK"]
    assert [h.manifest.model_version for h in hist] == ["v1-model", cand, "v1-model"] and hist[-1].previous_model_version == cand
    assert ctx.manifests.load_active("APEX-V1").model_version == "v1-model" and ctx.versions.active_version("APEX-V1").model_version == "v1-model"
    assert ctx.versions.get(cand).state == S.SUPERSEDED and ctx.versions.get(cand).was_ever(S.FROZEN_ACTIVE)  # preserved, never deleted
    assert hist[0].manifest.activated_at != hist[-1].manifest.activated_at and hist[0].activation_id != hist[-1].activation_id
    assert ctx.manifests.verify_chain()


def test_rollback_targets_and_approvers_are_restricted(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    with pytest.raises(ActivationRejected, match="only a previously"):
        pm.rollback(ctx, "APEX-V1", cand, "nehemiah", "never active", "cfg-1")
    pm.approve(ctx, cand, "nehemiah", "promote", "cfg-1", "APEX-V2", exp.experiment_id)
    with pytest.raises(ActivationRejected, match="human"):
        pm.rollback(ctx, "APEX-V1", "v1-model", "system", "auto", "cfg-1")
    with pytest.raises(ActivationRejected, match="reason"):
        pm.rollback(ctx, "APEX-V1", "v1-model", "nehemiah", " ", "cfg-1")
    with pytest.raises(ActivationRejected, match="only a previously"):
        pm.rollback(ctx, "APEX-V1", cand, "nehemiah", "already active", "cfg-1")


def test_rollback_refuses_when_the_old_artifact_no_longer_verifies(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    pm.approve(ctx, cand, "nehemiah", "promote", "cfg-1", "APEX-V2", exp.experiment_id)
    p = ctx.artifacts.path_for(ctx.versions.get("v1-model").artifact_hash)  # V1's stored frozen configuration
    p.write_text(p.read_text() + " ")
    with pytest.raises(ActivationRejected, match="artifact"):
        pm.rollback(ctx, "APEX-V1", "v1-model", "nehemiah", "back", "cfg-1")
    assert ctx.versions.active_version("APEX-V1").model_version == cand  # a refused rollback changes nothing


def test_version_attribution_by_time_and_historical_trades_are_never_rewritten(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    t0 = pd.Timestamp(ctx.manifests.load_active("APEX-V1").activated_at)
    trades_before = pd.DataFrame({"created_at": [(t0 + pd.Timedelta(seconds=1)).isoformat()], "model_version": ["v1-model"], "ticker": ["SPY"]})
    pm.approve(ctx, exp.spec.candidate_model_version, "nehemiah", "promote", "cfg-1", "APEX-V2", exp.experiment_id)
    t1 = pd.Timestamp(ctx.manifests.load_active("APEX-V1").activated_at)
    later = pd.DataFrame({"created_at": [(t1 + pd.Timedelta(seconds=1)).isoformat()], "model_version": [exp.spec.candidate_model_version], "ticker": ["SPY"]})
    trades = pd.concat([trades_before, later], ignore_index=True)
    out_df = attribute_trades_to_versions(trades, ctx.manifests, "APEX-V1")
    assert out_df["active_model_version"].tolist() == ["v1-model", exp.spec.candidate_model_version] and out_df["version_matches_record"].all()
    assert trades["model_version"].tolist() == ["v1-model", exp.spec.candidate_model_version]  # the trade rows themselves are untouched
    mismatched = attribute_trades_to_versions(trades.assign(model_version="something-else"), ctx.manifests, "APEX-V1")
    assert not mismatched["version_matches_record"].any()  # a trade whose recorded version disagrees with the activation log is surfaced
    assert ctx.manifests.version_at("APEX-V1", t0 - pd.Timedelta(days=1)) is None and ctx.manifests.version_at("APEX-V1", t1) == exp.spec.candidate_model_version
    empty = attribute_trades_to_versions(pd.DataFrame(columns=["created_at", "model_version"]), ctx.manifests, "APEX-V1")
    assert empty.empty
