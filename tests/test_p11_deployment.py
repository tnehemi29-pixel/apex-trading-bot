"""Deployment preflight, baseline registration, the deployment record and the research boundary (Phase 11 sections 1-2, 4-5, 6, 26, 33)."""

import dataclasses
import json

import pytest

from apex.ops import prospective as P
from apex.ops import release as REL
from apex.ops import static_audit as SA
from apex.ops.audit import AuditEventType as A
from apex.ops.repo_state import RepoState
from apex.research_lab.common import GovernanceError, IntegrityError, ModelState, OOSLockedError
from apex.research_lab.spec import PeriodSpec
from tests.lab_fixtures import dataset_definition, supported_spec
from tests.ops_fixtures import COMMIT, clean_state, make_ops
from tests.p11_fixtures import GOOD_REPORT, OK_PROBE, RELEASE, ROOT, make_deploy_env, stage_release


def _pre(ops, **kw):
    return P.run_preflight(ops, RELEASE, "PRE", ROOT, kw.get("probe", OK_PROBE))


def _fails(rep):
    return {c.name: c.code for c in rep.checks if not c.ok and c.severity == "CRITICAL"}


# ================================================================== preflight
def test_a_clean_release_home_passes_every_critical_preflight_check(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    rep = _pre(ops)
    assert rep.status == "READY" and _fails(rep) == {}
    names = {c.name for c in rep.checks}
    for n in ("release_manifest", "release_commit", "working_tree_clean", "release.release_hash", "release.tests_passed", "v1_artifact_hash", "configuration_hash", "research_root",
              "paper_storage", "data_provider", "base44_configuration", "no_live_brokerage_path", "diagnostics"):
        assert n in names, n


def test_each_critical_failure_blocks_with_its_own_reason_code(tmp_path, monkeypatch):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    ops.repo_state_provider = lambda: clean_state("b" * 40)
    assert _fails(_pre(ops)).get("release_commit") == "RELEASE_COMMIT_MISMATCH"
    ops.repo_state_provider = lambda: RepoState(COMMIT, False, "d" * 64, 3)
    assert _fails(_pre(ops)).get("working_tree_clean") == "WORKING_TREE_DIRTY"
    ops.repo_state_provider = lambda: clean_state(COMMIT)
    assert _fails(_pre(ops, probe=lambda: (False, "yfinance returned no daily bars for SPY"))).get("data_provider") == "DATA_PROVIDER_UNAVAILABLE"
    monkeypatch.setattr(SA, "full_audit", lambda root=ROOT: {"live_order_paths": ["apex/x.py: references the LIVE Alpaca trading host"]})
    assert _fails(_pre(ops)).get("no_live_brokerage_path") == "LIVE_BROKERAGE_PATH_OR_AUDIT_FAILURE"


def test_a_missing_or_tampered_release_manifest_blocks(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    p = REL.release_path(ops.root, RELEASE)
    d = json.loads(p.read_text())
    d["model_version"] = "sneaky"
    p.write_text(json.dumps(d))
    assert _fails(_pre(ops)).get("release_manifest") == "RELEASE_MANIFEST_INVALID"
    p.unlink()
    assert "release_manifest" in _fails(_pre(ops))


def test_tests_must_have_passed_on_this_exact_commit(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    (ops.root / "releases" / "test_report.json").write_text(json.dumps({**GOOD_REPORT, "failed": 2}))
    assert _fails(_pre(ops)).get("release.tests_passed") == "RELEASE_TESTS_PASSED"
    (ops.root / "releases" / "test_report.json").write_text(json.dumps({**GOOD_REPORT, "git_commit": "c" * 40}))
    assert "release.tests_ran_on_this_commit" in _fails(_pre(ops))


def test_a_changed_v1_definition_is_caught_by_the_artifact_hash_check(tmp_path, monkeypatch):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    from apex.ops import v1_baseline as VB
    real = VB.build_v1_frozen_definition
    monkeypatch.setattr(VB, "build_v1_frozen_definition", lambda root=ROOT: {**real(root), "extra": 1})
    assert _fails(_pre(ops)).get("v1_artifact_hash") == "V1_ARTIFACT_HASH_MISMATCH"


def test_base44_configuration_is_reported_but_never_blocks(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    rep = _pre(ops)
    b = next(c for c in rep.checks if c.name == "base44_configuration")
    assert not b.ok and b.severity == "WARNING" and "MISSING" in b.detail and rep.status == "READY"  # an unset dashboard endpoint queues jobs; it does not stop deployment
    full = make_deploy_env(tmp_path / "b", 2, deploy=False, env={"BASE44_PERFORMANCE_WEBHOOK_URL": "https://hooks.example.com/p", "BASE44_RESEARCH_WEBHOOK_URL": "https://hooks.example.com/r",
                                                                "BASE44_WEBHOOK_API_KEY": "secret-key-value-123"})[0]
    assert next(c for c in _pre(full).checks if c.name == "base44_configuration").ok
    assert "secret-key-value" not in json.dumps([c.__dict__ for c in _pre(full).checks])  # only CONFIGURED / MISSING is ever reported


def test_every_preflight_is_recorded_immutably_and_hashed(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    rep = _pre(ops)
    p = P.save_preflight(ops, rep)
    doc = json.loads(p.read_text())
    assert doc["status"] == "READY" and doc["report_hash"] and len(doc["checks"]) >= 12 and p.parent.name == "preflight"
    assert P.save_preflight(ops, rep) == p  # the same result is the same record, never rewritten
    assert ops.audit.read(A.DEPLOYMENT)


# ================================================================== registration and the deployment record
def test_initialization_registers_v1_as_frozen_active_and_records_the_deployment(tmp_path):
    ops, market, dep, _ = make_deploy_env(tmp_path, 2)
    active = ops.gov.versions.active_version("APEX-V1")
    assert active.model_version == "apex-v1-ensemble" and active.state == ModelState.FROZEN_ACTIVE  # FROZEN_ACTIVE = APEX-V1
    m = ops.gov.manifests.load_active("APEX-V1")
    rm = REL.load_release(REL.release_path(ops.root, RELEASE))
    for f in ("strategy_id", "strategy_version", "model_version", "feature_set_version", "config_version", "artifact_hash", "release_version", "approver_name", "approval_reason", "activation_timestamp"):
        assert getattr(dep, f), f
    assert (dep.strategy_id, dep.strategy_version, dep.model_version, dep.config_version) == ("APEX-V1", "APEX-V1", "apex-v1-ensemble", "CFG-V1-BASELINE")
    assert dep.artifact_hash == rm.artifact_hash == m.artifact_hash and dep.config_hash == rm.config_hash and dep.git_commit == COMMIT == rm.git_commit
    assert dep.active_manifest_hash == m.manifest_hash() and dep.approver_name == "nehemiah" and dep.period_type == "PROSPECTIVE_PAPER" and dep.release_hash == rm.release_hash
    assert dep.first_eligible_session_date == market.dates[0] and dep.data_provider == "yfinance" and set(dep.universe) >= {"SPY", "TLT"} and dep.benchmark_tickers == ("SPY",)
    assert dep.preflight_pre_hash and dep.preflight_post_hash


def test_initialization_creates_no_research_candidate_and_does_not_change_v1(tmp_path):
    ops, market, dep, _ = make_deploy_env(tmp_path, 2)
    assert [v.model_version for v in ops.gov.versions.all()] == ["apex-v1-ensemble"]  # no candidate, no experiment
    assert ops.gov.experiments.all() == [] and len(ops.gov.manifests.history("APEX-V1")) == 1
    assert ops.gov.manifests.load_active("APEX-V1").artifact_hash == REL.load_release(REL.release_path(ops.root, RELEASE)).artifact_hash


def test_the_deployment_record_is_immutable_and_tamper_evident(tmp_path):
    ops, market, dep, _ = make_deploy_env(tmp_path, 2)
    assert P.load_deployment(ops) == dep
    d = json.loads(P.deployment_path(ops).read_text())
    d["model_version"] = "another"
    P.deployment_path(ops).write_text(json.dumps(d))
    with pytest.raises(IntegrityError, match="modified"):
        P.load_deployment(ops)


def test_initialization_is_idempotent_for_the_same_release_and_refuses_another(tmp_path):
    ops, market, dep, _ = make_deploy_env(tmp_path, 2)
    again = P.init_deployment(ops, "someone-else", "again", RELEASE, ROOT, OK_PROBE)
    assert again == dep
    with pytest.raises(GovernanceError, match="already deployed"):
        P.init_deployment(ops, "nehemiah", "x", "apex-rc-other", ROOT, OK_PROBE)


def test_initialization_needs_a_named_approver_and_a_reason(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    for who, why in (("", "reason"), ("  ", "reason"), ("nehemiah", "")):
        with pytest.raises(GovernanceError, match="named approver"):
            P.init_deployment(ops, who, why, RELEASE, ROOT, OK_PROBE)
    assert P.load_deployment(ops) is None and not ops.gov.manifests.history("APEX-V1")  # nothing was registered


def test_a_blocked_preflight_registers_nothing(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    with pytest.raises(P.DeploymentBlocked) as e:
        P.init_deployment(ops, "nehemiah", "reason", RELEASE, ROOT, lambda: (False, "provider down"))
    assert any(c.code == "DATA_PROVIDER_UNAVAILABLE" for c in e.value.report.critical_failures)
    assert P.load_deployment(ops) is None and not ops.gov.manifests.history("APEX-V1") and list((ops.root / "prospective" / "preflight").glob("*PRE*.json"))  # the failed preflight IS recorded


def test_the_post_registration_preflight_includes_the_startup_gate(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)
    seen = {}

    class G:
        status, reason_codes, warnings = "READY", [], ["market closed: provider verified"]
    P.init_deployment(ops, "nehemiah", "reason", RELEASE, ROOT, OK_PROBE, lambda: seen.setdefault("called", G()))
    post = json.loads(next((ops.root / "prospective" / "preflight").glob("*POST*.json")).read_text())
    assert seen and any(c["name"] == "startup_safety_gate" and c["ok"] for c in post["checks"]) and any(c["name"] == "active_manifest_valid" for c in post["checks"])
    assert any(c["name"] == "frozen_active_is_v1" and c["ok"] for c in post["checks"])


def test_a_failing_startup_gate_blocks_the_deployment(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2, deploy=False)

    class G:
        status, reason_codes, warnings = "STARTUP_BLOCKED", ["RISK_ENGINE_FAILED"], []
    with pytest.raises(P.DeploymentBlocked):
        P.init_deployment(ops, "nehemiah", "reason", RELEASE, ROOT, OK_PROBE, lambda: G())
    assert P.load_deployment(ops) is None


# ================================================================== research boundary
def test_prospective_data_is_locked_from_research_from_the_first_eligible_session(tmp_path):
    ops, market, dep, _ = make_deploy_env(tmp_path, 2)
    assert P.prospective_locked(ops)
    locks = ops.gov.oos_locks.locks()
    assert any(l["start"] == dep.first_eligible_session_date and l["end"] == P.LOCK_END and set(dep.universe) <= set(l["universe"]) and "PROSPECTIVE_DATA" in l["reason"] for l in locks)


def test_an_experiment_that_would_train_or_select_on_prospective_data_is_refused(tmp_path):
    ops, market, dep, _ = make_deploy_env(tmp_path, 2)
    on_v1_universe = supported_spec(dataset=dataset_definition(universe=tuple(dep.universe[:2]), dataset_id="DS-V1U"))
    ok = ops.gov.experiments.preregister(on_v1_universe, "tester")  # a historical window on the V1 universe is fine
    assert ok.experiment_id
    reaching = dataclasses.replace(on_v1_universe, hypothesis="reaches into the prospective window", research_period=dataclasses.replace(on_v1_universe.research_period, end="2099-01-01"))
    with pytest.raises(OOSLockedError, match="forbidden"):
        ops.gov.experiments.preregister(reaching, "tester")  # research / validation windows may not overlap PROSPECTIVE data
    for purpose in ("FITTING", "MODEL_SELECTION", "THRESHOLD_SELECTION", "FEATURE_SELECTION", "HYPERPARAMETER_SELECTION", "ITERATION"):
        with pytest.raises(OOSLockedError):
            ops.gov.oos_locks.assert_period_usable(PeriodSpec(dep.first_eligible_session_date, "2030-01-01"), list(dep.universe), purpose, None)  # neither training nor model selection


def test_research_code_cannot_read_prospective_or_paper_data():
    assert SA.research_cannot_read_prospective(ROOT) == []
    assert "research_cannot_read_prospective" in SA.full_audit(ROOT)


def test_no_live_brokerage_functionality_exists_in_a_deployed_home(tmp_path):
    ops, *_ = make_deploy_env(tmp_path, 2)
    assert SA.live_order_submission_possible(ROOT) is False and all(not v for v in SA.full_audit(ROOT).values())


_ = (make_ops, stage_release, A)
