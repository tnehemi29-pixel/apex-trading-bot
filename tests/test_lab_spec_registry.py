"""Experiment registry, preregistration, immutability, versioning, lineage of experiments
(spec sections 3, 4, 5, 15, 31, 37 'Experiment Registry')."""

import json

import pytest

from apex.research_lab.common import (
    ExperimentStatus, ExperimentType, GovernanceError, PreregistrationViolation, SpecError, canonical_json, hash_of,
)
from apex.research_lab.registry import ExperimentRegistry
from apex.research_lab.spec import (
    ModelSpec, PeriodSpec, ResourceLimits, StatisticalPlan, differing_components, spec_from_dict, spec_to_dict, validate_spec,
)
from tests.lab_fixtures import arm, challenger_models, make_ctx, make_spec, supported_spec


# ------------------------------------------------------------------ preregistration hash
def test_preregistration_hash_is_deterministic_and_covers_the_whole_spec():
    a, b = make_spec(), make_spec()
    assert a.preregistration_hash() == b.preregistration_hash() == hash_of(a)
    assert a.canonical() == b.canonical()
    for change in ({"hypothesis": "different"}, {"random_seed": 8}, {"config_version": "cfg-2"}, {"code_version": "other"},
                   {"statistics": StatisticalPlan(alpha=0.01, experiment_family_id="FAM-TEST")}, {"resources": ResourceLimits(max_runtime_seconds=1.0)},
                   {"oos_period": PeriodSpec("2022-07-01", "2023-05-31")}):
        assert make_spec(**change).preregistration_hash() != a.preregistration_hash(), change


def test_canonical_json_is_order_and_type_stable():
    assert canonical_json({"b": 1, "a": [2, 1]}) == canonical_json({"a": [2, 1], "b": 1}) == '{"a":[2,1],"b":1}'
    assert canonical_json({"x": float("nan"), "y": float("inf")}) == '{"x":null,"y":null}'  # a spec/result never carries a non-finite number


def test_spec_roundtrips_through_storage_with_identical_hash():
    s = make_spec()
    assert spec_from_dict(spec_to_dict(s)).preregistration_hash() == s.preregistration_hash()


def test_frozen_spec_cannot_be_mutated():
    s = make_spec()
    with pytest.raises(Exception):
        s.hypothesis = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        s.challenger.models[0].hyperparameters["lookback"] = 99  # type: ignore[index]


# ------------------------------------------------------------------ registry
def test_create_experiment_records_every_required_field(tmp_path):
    ctx = make_ctx(tmp_path)
    exp = ctx.experiments.preregister(make_spec(), "nehemiah")
    assert exp.experiment_id == f"EXP-{exp.preregistration_hash[:12]}" and exp.status == ExperimentStatus.PREREGISTERED
    for f in ("experiment_id", "created_at", "created_by", "hypothesis", "description", "strategy_id", "parent_strategy_version", "candidate_model_version",
              "feature_set_version", "dataset_definition", "research_period", "validation_period", "oos_period", "prospective_period", "asset_universe",
              "regime_definition", "objective_metrics", "transaction_cost_assumptions", "status", "preregistration_hash", "code_version", "config_version",
              "random_seed", "result_summary"):
        assert hasattr(exp, f), f
    assert exp.created_by == "nehemiah" and exp.asset_universe == ("AAA", "BBB") and exp.random_seed == 7 and exp.result_summary is None
    assert exp.transaction_cost_assumptions["cost_bps"] == 5.0 and exp.dataset_definition["dataset_id"] == "DS-TEST-1"


def test_registering_the_same_specification_is_idempotent(tmp_path):
    ctx = make_ctx(tmp_path)
    a = ctx.experiments.preregister(make_spec(), "x")
    b = ctx.experiments.preregister(make_spec(), "someone-else")
    assert a.experiment_id == b.experiment_id and len(ctx.experiments.all()) == 1 and b.created_by == "x"


def test_preregistration_is_immutable_update_is_refused(tmp_path):
    ctx = make_ctx(tmp_path)
    exp = ctx.experiments.preregister(make_spec(), "x")
    with pytest.raises(PreregistrationViolation, match="amend"):
        ctx.experiments.update_spec(exp.experiment_id, make_spec(hypothesis="hindsight"))
    assert ctx.experiments.get(exp.experiment_id).hypothesis == make_spec().hypothesis


def test_modifying_a_preregistration_creates_a_new_experiment_and_keeps_the_old_one(tmp_path):
    ctx = make_ctx(tmp_path)
    old = ctx.experiments.preregister(make_spec(), "x")
    new = ctx.experiments.amend(old.experiment_id, make_spec(random_seed=99), "x")
    assert new.experiment_id != old.experiment_id and new.supersedes == old.experiment_id
    old_after = ctx.experiments.get(old.experiment_id)
    assert old_after.status == ExperimentStatus.SUPERSEDED and old_after.amended_by == new.experiment_id
    assert old_after.random_seed == 7 and old_after.preregistration_hash == old.preregistration_hash  # untouched
    assert ctx.experiments.amend(new.experiment_id, make_spec(random_seed=99), "x").experiment_id == new.experiment_id  # no-op amendment


def test_amending_a_started_experiment_keeps_its_status_and_results(tmp_path):
    ctx = make_ctx(tmp_path)
    old = ctx.experiments.preregister(make_spec(), "x")
    ctx.experiments.set_status(old.experiment_id, ExperimentStatus.RUNNING)
    new = ctx.experiments.amend(old.experiment_id, make_spec(random_seed=5), "x")
    assert ctx.experiments.get(old.experiment_id).status == ExperimentStatus.RUNNING and new.status == ExperimentStatus.PREREGISTERED


def test_tampering_with_a_stored_spec_is_detected_on_read(tmp_path):
    ctx = make_ctx(tmp_path)
    exp = ctx.experiments.preregister(make_spec(), "x")
    path = tmp_path / "lab" / "experiments.jsonl"
    rec = json.loads(path.read_text().splitlines()[0])
    rec["spec"]["hypothesis"] = "rewritten after seeing results"
    path.write_text(json.dumps(rec) + "\n")
    with pytest.raises(PreregistrationViolation):
        ctx.experiments.get(exp.experiment_id)
    with pytest.raises(PreregistrationViolation):
        ctx.experiments.verify_preregistration(exp.experiment_id)


def test_status_transitions_are_enforced_and_recorded(tmp_path):
    ctx = make_ctx(tmp_path)
    e = ctx.experiments.preregister(make_spec(), "x").experiment_id
    R = ctx.experiments
    with pytest.raises(GovernanceError):
        R.set_status(e, ExperimentStatus.COMPLETED)  # cannot complete what never ran
    R.set_status(e, ExperimentStatus.RUNNING, "go")
    R.set_status(e, ExperimentStatus.FAILED, "boom")
    R.set_status(e, ExperimentStatus.RUNNING, "retry")
    R.set_status(e, ExperimentStatus.COMPLETED)
    with pytest.raises(GovernanceError):
        R.set_status(e, ExperimentStatus.RUNNING)
    assert [h[1] for h in R.status_history(e)] == ["PREREGISTERED", "RUNNING", "FAILED", "RUNNING", "COMPLETED"]
    assert R.started_at(e) is not None


def test_registry_survives_restart_and_a_torn_final_write(tmp_path):
    ctx = make_ctx(tmp_path)
    e = ctx.experiments.preregister(make_spec(), "x").experiment_id
    path = tmp_path / "lab" / "experiments.jsonl"
    with open(path, "a") as f:
        f.write('{"event": "STATUS", "experiment_id": "' + e + '", "sta')  # crash mid-append
    reopened = ExperimentRegistry(path)
    assert reopened.get(e).status == ExperimentStatus.PREREGISTERED and reopened.torn_tail()


def test_corruption_before_the_tail_is_an_error(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.experiments.preregister(make_spec(), "x")
    ctx.experiments.preregister(make_spec(random_seed=2), "x")
    path = tmp_path / "lab" / "experiments.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("garbage\n" + "\n".join(lines[1:]) + "\n")
    with pytest.raises(GovernanceError):
        ctx.experiments.all()


def test_experiment_versioning_via_supersedes_chain_and_references(tmp_path):
    from apex.research_lab.lineage import build_lineage
    ctx = make_ctx(tmp_path)
    a = ctx.experiments.preregister(make_spec(), "x")
    b = ctx.experiments.amend(a.experiment_id, make_spec(random_seed=1), "x")
    g = build_lineage(ctx)
    assert (f"experiment:{a.experiment_id}", f"experiment:{b.experiment_id}", "amends") in [(e.source, e.target, e.relation) for e in g.edges]
    assert "research:research/2021_2024_oos_validation_report.md" in g.nodes  # prior research is REFERENCED, never replaced
    assert g.parents(f"experiment:{b.experiment_id}", "references") == ["research:research/2021_2024_oos_validation_report.md"]


def test_family_hypothesis_count_counts_every_preregistered_hypothesis(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.experiments.preregister(make_spec(), "x")
    ctx.experiments.preregister(make_spec(random_seed=2, statistics=StatisticalPlan(n_hypotheses=3, experiment_family_id="FAM-TEST")), "x")
    ctx.experiments.preregister(make_spec(random_seed=3, statistics=StatisticalPlan(experiment_family_id="OTHER")), "x")
    assert ctx.experiments.family_hypothesis_count("FAM-TEST") == 4 and ctx.experiments.family_hypothesis_count("OTHER") == 1


# ------------------------------------------------------------------ validation
def test_all_ten_experiment_types_exist():
    assert {t.value for t in ExperimentType} == {"FEATURE_TEST", "MODEL_TEST", "LABEL_TEST", "REGIME_TEST", "EXECUTION_TEST", "COST_SENSITIVITY", "ROBUSTNESS_TEST",
                                                 "ASSET_EXTENSION", "OPTIONS_RESEARCH", "DRIFT_ANALYSIS"}


def test_a_valid_spec_has_no_problems():
    assert validate_spec(make_spec()) == [] and validate_spec(supported_spec()) == []


@pytest.mark.parametrize("over,needle", [
    ({"hypothesis": "  "}, "hypothesis"), ({"candidate_model_version": ""}, "candidate_model_version"),
    ({"statistics": StatisticalPlan(multiple_testing_method="FDR")}, "multiple_testing_method"),
    ({"statistics": StatisticalPlan(alpha=1.5)}, "alpha"),
    ({"resources": ResourceLimits(max_candidate_count=2)}, "max_candidate_count"),
])
def test_invalid_specs_are_refused_at_registration(tmp_path, over, needle):
    with pytest.raises(SpecError, match=needle):
        make_ctx(tmp_path).experiments.preregister(make_spec(**over), "x")


def test_arbitrary_model_families_cannot_be_named_in_a_spec():
    bad = make_spec(challenger=arm("challenger", (ModelSpec("os.system", {}),)))
    assert any("not a whitelisted" in p for p in validate_spec(bad))


def test_walk_forward_step_smaller_than_test_is_refused():
    from apex.research_lab.spec import WalkForwardSpec
    assert any("step" in p for p in validate_spec(make_spec(walk_forward=WalkForwardSpec(test=63, step=20))))


def test_one_change_at_a_time_per_experiment_type():
    from apex.research_lab.spec import FeatureSetSpec
    both = make_spec(challenger=arm("c", challenger_models(), cost_bps=9.0))  # MODEL_TEST that also changes cost
    assert any("also differs in ['cost_bps']" in p for p in validate_spec(both))
    ok_cost = make_spec(experiment_type=ExperimentType.COST_SENSITIVITY, challenger=arm("c", cost_bps=9.0))
    assert validate_spec(ok_cost) == []
    same = make_spec(challenger=arm("c"))
    assert any("identical" in p for p in validate_spec(same))
    assert differing_components(arm("a"), arm("b", challenger_models())) == {"models"}
    feat = make_spec(experiment_type=ExperimentType.FEATURE_TEST, challenger=arm("c", feature_set=FeatureSetSpec("F2", ("rsi_14",))))
    assert validate_spec(feat) == []


def test_periods_reject_inverted_dates():
    with pytest.raises(SpecError):
        PeriodSpec("2022-01-02", "2022-01-01")
