"""Configuration registry, APEX-V1 baseline registration, active-manifest verification and dirty-tree protection
(Phase 9 sections 2, 3, 5, 6, 16, 17, 32, 36 'Manifest')."""

import ast
import json
from pathlib import Path

import pytest

from apex.ops.config_registry import SECTIONS, ConfigError, ConfigRegistry
from apex.ops.manifest_check import ManifestVerificationError, load_and_verify_manifest, verify_active_manifest
from apex.ops.v1_baseline import (
    BaselineError, V1_CONFIG_VERSION, V1_MODEL_VERSION, build_v1_frozen_definition, build_v1_research_provenance, extract_v1_from_daily_job, register_v1_baseline,
    v1_config_sections,
)
from apex.research_lab import promotion as pm
from apex.research_lab.common import ActivationRejected, IntegrityError, ModelState
from tests.ops_fixtures import make_ops, register_baseline
from tests.lab_flow import to_pending  # noqa: F401  (imported for the promotion-path tests below)

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ configuration registry
def _sections(**over):
    s = {n: {"k": n} for n in SECTIONS}
    s.update(over)
    return s


def test_seven_sections_are_required(tmp_path):
    reg = ConfigRegistry(tmp_path / "c.jsonl")
    assert SECTIONS == ("strategy", "portfolio_risk", "execution_simulation", "data", "research", "reporting", "system")
    with pytest.raises(ConfigError, match="missing"):
        reg.register("C1", {"strategy": {}}, "x")
    with pytest.raises(ConfigError, match="unexpected"):
        reg.register("C1", {**_sections(), "extra": {}}, "x")


def test_versions_are_immutable_and_hash_each_section(tmp_path):
    reg = ConfigRegistry(tmp_path / "c.jsonl")
    v = reg.register("C1", _sections(), "first")
    assert set(v.section_hashes) == set(SECTIONS) and v.parent_version is None and not v.strategy_changed
    assert reg.register("C1", _sections(), "again").config_hash == v.config_hash  # idempotent
    with pytest.raises(ConfigError, match="immutable"):
        reg.register("C1", _sections(data={"k": "changed"}), "x")


def test_a_change_in_one_section_is_not_a_strategy_change(tmp_path):
    reg = ConfigRegistry(tmp_path / "c.jsonl")
    reg.register("C1", _sections(), "root")
    v2 = reg.register("C2", _sections(reporting={"k": "new daily format"}), "reporting only", parent_version="C1")
    assert reg.diff("C1", "C2") == ["reporting"] and not v2.strategy_changed
    v3 = reg.register("C3", _sections(portfolio_risk={"max_positions": 5}, data={"provider": "x"}), "risk+data", parent_version="C1")
    assert reg.diff("C1", "C3") == ["portfolio_risk", "data"] and not v3.strategy_changed


def test_a_strategy_section_change_is_detected_and_needs_an_explicit_acknowledgement(tmp_path):
    reg = ConfigRegistry(tmp_path / "c.jsonl")
    reg.register("C1", _sections(), "root")
    with pytest.raises(ConfigError, match="research/promotion"):
        reg.register("C2", _sections(strategy={"qualifying_regimes": ["Bear"]}), "sneaky", parent_version="C1")
    v = reg.register("C2", _sections(strategy={"qualifying_regimes": ["Bear"]}), "approved new strategy", parent_version="C1", acknowledge_strategy_change=True)
    assert v.strategy_changed and reg.diff("C1", "C2") == ["strategy"]
    with pytest.raises(ConfigError, match="unknown parent"):
        reg.register("C9", _sections(), "x", parent_version="NOPE")


def test_configuration_tampering_is_detected(tmp_path):
    p = tmp_path / "c.jsonl"
    reg = ConfigRegistry(p)
    reg.register("C1", _sections(), "root")
    rec = json.loads(p.read_text())
    rec["sections"]["strategy"] = {"k": "edited"}
    p.write_text(json.dumps(rec) + "\n")
    with pytest.raises(IntegrityError, match="tampered"):
        reg.get("C1")
    with pytest.raises(ConfigError):
        ConfigRegistry(tmp_path / "none.jsonl").get("C1")


# ------------------------------------------------------------------ V1 definition is extracted from the repository, not retyped
def test_v1_definition_matches_the_daily_job_constants():
    d = build_v1_frozen_definition()
    tree = ast.parse((ROOT / "scripts" / "prospective_daily_job.py").read_text())
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(tree)
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("STRATEGY_VERSION", "UNIVERSE", "QUALIFYING_REGIMES", "COST_BPS")}
    s = d["strategy"]
    assert s["strategy_version"] == consts["STRATEGY_VERSION"] == "APEX-V1" and s["universe"] == consts["UNIVERSE"] and set(s["qualifying_regimes"]) == consts["QUALIFYING_REGIMES"]
    assert s["cost_bps"] == consts["COST_BPS"] and s["sizing"] == {"function": "volatility_target_sizing", "target_annual_vol": 0.05, "max_leverage": 0.5, "min_confidence": 0.05}
    assert s["model"]["momentum"] == {"lookback": 20, "horizon": 5} and s["model"]["mean_reversion"] == {"window": 20, "horizon": 5} and s["lookback_years"] == 10


def test_the_two_repository_copies_of_the_v1_rule_agree_or_the_baseline_fails_closed(monkeypatch):
    from apex.intraday import strategy_gate
    monkeypatch.setattr(strategy_gate, "APEX_V1_QUALIFYING_REGIMES", {"Bear / High Vol"})
    with pytest.raises(BaselineError, match="disagrees"):
        build_v1_frozen_definition()


def test_extraction_fails_closed_when_the_script_changes_shape(tmp_path):
    bad = tmp_path / "job.py"
    bad.write_text("STRATEGY_VERSION = 'APEX-V1'\n")
    with pytest.raises(BaselineError, match="expected frozen-V1 shape"):
        extract_v1_from_daily_job(bad)


def test_definition_is_content_addressed_and_stable_and_carries_a_code_fingerprint():
    a, b = build_v1_frozen_definition(), build_v1_frozen_definition()
    from apex.research_lab.common import hash_of
    assert hash_of(a) == hash_of(b) and set(a) == {"strategy", "code_fingerprint", "feature_set"}
    assert "scripts/prospective_daily_job.py" in a["code_fingerprint"] and all(len(h) == 64 for h in a["code_fingerprint"].values())
    p = build_v1_research_provenance()
    assert p["anchor_commit"] == "c75d151bc048367656c0fa64ac0587d695bd5cc4" and "research/prospective_v1_spec.md" in p["files"]


def test_baseline_config_sections_come_from_the_repositorys_real_defaults():
    from apex.intraday.risk_engine import RiskLimits
    from apex.research_lab.common import to_plain
    sec = v1_config_sections(build_v1_frozen_definition())
    assert set(sec) == set(SECTIONS) and sec["portfolio_risk"]["risk_limits"] == to_plain(RiskLimits()) and sec["data"]["provider"] == "yfinance"
    assert set(sec["execution_simulation"]) == {"execution", "entry", "exit"}


# ------------------------------------------------------------------ baseline registration
def test_v1_is_registered_as_frozen_active_with_full_provenance(tmp_path):
    ops = make_ops(tmp_path)
    reg = register_baseline(ops)
    gov = ops.gov
    assert not reg.already_registered and reg.event.kind == "BASELINE" and reg.event.approver_name == "nehemiah"
    v = gov.versions.get(V1_MODEL_VERSION)
    assert v.state == ModelState.FROZEN_ACTIVE and gov.versions.active_version("APEX-V1").model_version == V1_MODEL_VERSION
    m = gov.manifests.load_active("APEX-V1")
    assert (m.strategy_id, m.strategy_version, m.model_version, m.feature_set_version, m.configuration_version) == ("APEX-V1", "APEX-V1", V1_MODEL_VERSION, "V1-CLOSE-ONLY", V1_CONFIG_VERSION)
    assert m.artifact_hash == reg.artifact_hash and gov.artifacts.verify_config(m.artifact_hash) and m.activated_at
    rec = gov.manifests.history("APEX-V1")[0]
    prov = rec.approval["provenance"]
    assert prov["code_version"] and prov["working_tree_clean"] is True and prov["research_provenance"]["anchor_commit"] and prov["config_hash"] == reg.config.config_hash
    assert rec.approval["candidate_hash"] == reg.artifact_hash and rec.approval["new_active_hash"] == m.manifest_hash() and rec.approval["previous_active_hash"] is None
    assert gov.features.status("V1-CLOSE-ONLY") == "ACTIVE" and gov.datasets.get_hash("APEX-V1-YF-1D-ROLLING10Y")
    assert ops.configs.get(V1_CONFIG_VERSION).sections["strategy"]["strategy_version"] == "APEX-V1"


def test_baseline_registration_is_idempotent_and_reproducible(tmp_path):
    ops = make_ops(tmp_path)
    first = register_baseline(ops)
    again = register_baseline(ops)
    assert again.already_registered and again.artifact_hash == first.artifact_hash and again.event.activation_id == first.event.activation_id
    assert len(ops.gov.manifests.history("APEX-V1")) == 1
    other = make_ops(tmp_path / "second")
    assert register_baseline(other).artifact_hash == first.artifact_hash  # same repository => same content address


def test_a_changed_v1_cannot_be_re_registered_as_the_baseline(tmp_path, monkeypatch):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    import apex.ops.v1_baseline as vb
    real = vb.CODE_FINGERPRINT_FILES
    monkeypatch.setattr(vb, "_file_hash", lambda root, rel: "f" * 64 if rel == "apex/models/momentum.py" else __import__("hashlib").sha256((root / rel).read_bytes()).hexdigest())
    monkeypatch.setattr(vb, "CODE_FINGERPRINT_FILES", real)
    with pytest.raises(BaselineError, match="APEX-V2"):
        register_baseline(ops)


def test_baseline_registration_needs_a_human_and_a_clean_tree(tmp_path):
    with pytest.raises(ActivationRejected, match="human"):
        register_baseline(make_ops(tmp_path / "a"), approver="system")
    with pytest.raises(ActivationRejected, match="working tree is not clean"):
        register_baseline(make_ops(tmp_path / "b", clean=False))
    assert make_ops(tmp_path / "c", clean=False).gov.manifests.history("APEX-V1") == []  # nothing was activated


def test_dirty_tree_activation_can_be_allowed_only_by_explicit_configuration(tmp_path):
    from apex.ops.context import OpsContext
    from apex.ops.repo_state import RepoState
    ops = OpsContext.open(tmp_path / "h", repo_state_provider=lambda: RepoState("c" * 40, False, "e" * 64, 2), env={}, allow_dirty_activation=True)
    reg = register_v1_baseline(ops.gov, ops.configs, "nehemiah")
    prov = ops.gov.manifests.history("APEX-V1")[0].approval["provenance"]
    assert prov["working_tree_clean"] is False and prov["uncommitted_file_hash"] == "e" * 64  # allowed, but the dirty state is on the record
    assert reg.event.working_tree_clean is False


def test_behavior_neutrality_registration_changes_no_strategy_files(tmp_path):
    from apex.ops.v1_baseline import CODE_FINGERPRINT_FILES
    import hashlib
    before = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE_FINGERPRINT_FILES}
    register_baseline(make_ops(tmp_path))
    assert before == {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE_FINGERPRINT_FILES}


# ------------------------------------------------------------------ manifest verification
def _ops_with_baseline(tmp_path):
    ops = make_ops(tmp_path)
    register_baseline(ops)
    return ops


def test_the_active_manifest_loads_and_verifies_by_default(tmp_path):
    ops = _ops_with_baseline(tmp_path)
    res = verify_active_manifest(ops, "APEX-V1")
    assert res.ok and res.failures == [] and {n for n, _, _ in res.checks} >= {"activation_log_chain", "manifest_present", "schema", "artifact_hash", "feature_compatibility",
                                                                                "configuration_compatibility", "strategy_compatibility", "single_active_version"}
    m = load_and_verify_manifest(ops, "APEX-V1", "test")
    assert m.model_version == V1_MODEL_VERSION and ops.health.status_of("active_manifest").value == "HEALTHY"
    assert [r["event_type"] for r in ops.audit.read() if r["subsystem"] == "active_manifest"] == ["MANIFEST_LOAD"]


def test_missing_manifest_fails_closed(tmp_path):
    ops = make_ops(tmp_path)
    with pytest.raises(ManifestVerificationError, match="manifest_present"):
        load_and_verify_manifest(ops, "APEX-V1")
    ev = [r for r in ops.audit.read() if r["event_type"] == "MANIFEST_FAILURE"]
    assert len(ev) == 1 and ev[0]["severity"] == "ERROR" and ev[0]["detail"]["failed_checks"] and ops.health.status_of("active_manifest").value == "FAILED"


def _break(ops, what):
    gov = ops.gov
    m = gov.manifests.load_active("APEX-V1")
    if what == "artifact_missing":
        gov.artifacts.path_for(m.artifact_hash).unlink()
    elif what == "artifact_corrupt":
        p = gov.artifacts.path_for(m.artifact_hash)
        p.write_text(p.read_text() + " ")
    elif what == "manifest_hash":
        p = ops.gov.root / "activations.jsonl"
        rec = json.loads(p.read_text())
        rec["manifest"]["model_version"] = "evil"
        p.write_text(json.dumps(rec) + "\n")
    elif what == "config_missing":
        (ops.root / "ops" / "configs.jsonl").unlink()
    elif what == "config_tampered":
        p = ops.root / "ops" / "configs.jsonl"
        rec = json.loads(p.read_text())
        rec["sections"]["strategy"]["cost_bps"] = 99
        p.write_text(json.dumps(rec) + "\n")
    elif what == "model_state":
        gov.versions._append_transition(m.model_version, ModelState.FROZEN_ACTIVE, ModelState.SUPERSEDED, "x", "y", {})
    elif what == "feature_research_only":
        (ops.gov.root / "features.jsonl").write_text((ops.gov.root / "features.jsonl").read_text().split("\n")[0] + "\n")
    elif what == "dataset_ref":
        (ops.gov.root / "datasets.jsonl").write_text("")


@pytest.mark.parametrize("what,failing", [
    ("artifact_missing", "artifact_hash"), ("artifact_corrupt", "artifact_hash"), ("manifest_hash", "activation_log_chain"), ("config_missing", "configuration_registered"),
    ("config_tampered", "configuration_registered"), ("model_state", "model_state"), ("feature_research_only", "feature_compatibility"), ("dataset_ref", "dataset_reference"),
])
def test_every_kind_of_manifest_damage_is_detected_and_blocks_startup(tmp_path, what, failing):
    ops = _ops_with_baseline(tmp_path)
    assert verify_active_manifest(ops, "APEX-V1").ok
    _break(ops, what)
    res = verify_active_manifest(ops, "APEX-V1")
    assert not res.ok and any(f.startswith(failing) for f in res.failures), res.failures
    with pytest.raises(ManifestVerificationError):
        load_and_verify_manifest(ops, "APEX-V1", "startup")


def test_strategy_version_and_schema_mismatches_are_detected(tmp_path):
    ops = _ops_with_baseline(tmp_path)
    res = verify_active_manifest(ops, "APEX-OTHER")
    assert not res.ok  # no activation recorded for a different strategy id
    p = ops.gov.root / "model_versions.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    rows[0]["strategy_id"] = "APEX-OTHER"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert any(f.startswith("strategy_compatibility") for f in verify_active_manifest(ops, "APEX-V1").failures)


def test_version_mismatch_between_config_and_manifest_is_detected(tmp_path):
    ops = _ops_with_baseline(tmp_path)
    p = ops.gov.root / "model_versions.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    rows[0]["config_version"] = "CFG-OTHER"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert any(f.startswith("configuration_compatibility") for f in verify_active_manifest(ops, "APEX-V1").failures)


# ------------------------------------------------------------------ dirty-tree gating for promotions and rollbacks + audit hashes
def _lab_ops(tmp_path, clean=True):
    """A governance lab (Phase 8 flow) on an OpsContext-shaped clean/dirty repo provider."""
    from tests.lab_flow import to_pending as tp
    return tp(tmp_path)


def test_promotion_approval_and_rollback_are_blocked_on_a_dirty_tree_by_default(tmp_path):
    from apex.ops.repo_state import RepoState
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    ctx.repo_state_provider = lambda: RepoState("c" * 40, False, "9" * 64, 4)
    with pytest.raises(ActivationRejected, match="working tree is not clean"):
        pm.approve(ctx, cand, "nehemiah", "ok", "cfg-1", "APEX-V2", exp.experiment_id)
    assert ctx.versions.get(cand).state == ModelState.PROMOTION_PENDING
    ctx.allow_dirty_activation = True
    ev = pm.approve(ctx, cand, "nehemiah", "ok", "cfg-1", "APEX-V2", exp.experiment_id)
    assert ev.working_tree_clean is False and ev.uncommitted_file_hash == "9" * 64
    ctx.allow_dirty_activation = False
    with pytest.raises(ActivationRejected, match="working tree is not clean"):
        pm.rollback(ctx, "APEX-V1", "v1-model", "nehemiah", "back", "cfg-1")


def test_approval_records_the_hash_linked_audit_fields(tmp_path):
    ctx, exp, runner, out, src = to_pending(tmp_path)
    cand = exp.spec.candidate_model_version
    v1_hash = ctx.manifests.history("APEX-V1")[-1].manifest_hash
    ev = pm.approve(ctx, cand, "nehemiah", "reasoned", "cfg-1", "APEX-V2", exp.experiment_id)
    rec = ctx.manifests.history("APEX-V1")[-1]
    assert ev.approver_name == "nehemiah" and ev.candidate_hash == ctx.versions.get(cand).artifact_hash and ev.previous_active_hash == v1_hash
    assert ev.new_active_hash == rec.manifest_hash == rec.manifest.manifest_hash() and rec.approval["approval_reason"] == "reasoned" and rec.approval["approval_timestamp"]
    assert rec.previous_manifest_hash == v1_hash and ctx.manifests.verify_chain()  # the record chain links previous -> new
    roll = pm.rollback(ctx, "APEX-V1", "v1-model", "nehemiah", "back", "cfg-1")
    assert roll.previous_active_hash == rec.manifest_hash and roll.new_active_hash == ctx.manifests.history("APEX-V1")[-1].manifest_hash
