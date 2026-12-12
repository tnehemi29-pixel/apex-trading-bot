"""Phase 14 -- the research factory: automated hypothesis generation and experiment drafting (section 14.8). The
factory may create hypotheses, draft experiments and check prerequisites; it never activates a model, submits an
order, or preregisters anything without a named human."""

import dataclasses
from pathlib import Path

import pytest

from apex.ops import static_audit as SA
from apex.quant.research_factory import (HypothesisError, ResearchDesign, ResearchFactory, ResearchIdeaGenerator, ResearchMemory, ScheduleDecision,
                                         StructuredHypothesis, classify_hypothesis, research_schedule_decision)
from apex.research_lab.common import GovernanceError, OOSLockedError
from apex.research_lab.drift import ResearchEvent
from tests.lab_fixtures import RESEARCH, VALIDATION, arm, challenger_models, dataset_definition, make_ctx

ROOT = Path(__file__).resolve().parents[1]


def _event(kind="DRIFT", trigger_type="FEATURE_DRIFT", severity="HIGH", target="AAA:signal", event_id="EVT-test1") -> ResearchEvent:
    return ResearchEvent(event_id, kind, trigger_type, severity, target, {"detector": "signal", "note": "synthetic for testing"}, "2026-01-05T00:00:00+00:00")


# ================================================================== structured hypotheses
def test_a_hypothesis_missing_any_required_field_is_rejected():
    complete = dict(statement="s", motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    StructuredHypothesis(**complete)  # the complete one is fine
    for missing in complete:
        bad = dict(complete)
        bad[missing] = "   "  # blank / whitespace-only counts as missing
        with pytest.raises(HypothesisError, match=missing):
            StructuredHypothesis(**bad)


def test_hypothesis_ids_are_deterministic_content_hashes():
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    a = StructuredHypothesis(statement="A momentum edge on SPY", **kw)
    b = StructuredHypothesis(statement="A momentum edge on SPY", **kw)
    c = StructuredHypothesis(statement="A different hypothesis", **kw)
    assert a.hypothesis_id == b.hypothesis_id and a.hypothesis_id != c.hypothesis_id and a.hypothesis_id.startswith("HYP-")


# ================================================================== idea generation from drift
def test_generating_from_a_drift_event_produces_every_required_field_and_traces_to_the_source():
    gen = ResearchIdeaGenerator()
    h = gen.from_drift_event(_event(), min_severity="MODERATE")
    assert h is not None
    for f in ("statement", "motivation", "expected_mechanism", "what_data", "what_population", "what_outcome", "how_measured"):
        assert getattr(h, f).strip()
    assert h.source_event_id == "EVT-test1" and "AAA:signal" in h.motivation


def test_a_low_severity_event_below_threshold_produces_no_hypothesis():
    gen = ResearchIdeaGenerator()
    assert gen.from_drift_event(_event(severity="LOW"), min_severity="MODERATE") is None


def test_from_finding_assembles_a_human_supplied_idea_without_inventing_any_field():
    gen = ResearchIdeaGenerator()
    h = gen.from_finding(statement="s", motivation="a strategy limitation observed in review", expected_mechanism="e", what_data="d",
                         what_population="p", what_outcome="o", how_measured="h")
    assert h.statement == "s" and h.motivation == "a strategy limitation observed in review"
    with pytest.raises(HypothesisError):
        gen.from_finding(statement="", motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")


# ================================================================== duplicate detection
def test_classify_hypothesis_returns_new_related_or_duplicate():
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    h = StructuredHypothesis(statement="A momentum signal drift was observed on SPY and should be re-tested", **kw)
    assert classify_hypothesis(h, existing_hypotheses=["a completely unrelated finding about option liquidity on TLT"]) == "NEW"
    near_exact = "should be re-tested momentum signal drift was observed SPY and on A"  # same significant words, reordered -- near-total overlap
    assert classify_hypothesis(h, existing_hypotheses=[near_exact]) == "DUPLICATE"
    # 3 of h's 6 significant words shared ("momentum", "drift", "signal") plus 2 unrelated ones -> intersection/union = 3/8 = 0.375, inside the RELATED band
    half_overlap = "momentum drift signal plus zebra"
    from apex.quant.research_factory import _similarity
    assert 0.35 <= _similarity(h.statement, half_overlap) < 0.8
    assert classify_hypothesis(h, existing_hypotheses=[half_overlap]) == "RELATED"


def test_a_duplicate_is_not_automatically_rerun():
    """Section 14.5: 'A duplicate should not automatically be rerun unless explicitly configured' -- classify_hypothesis
    is purely informational; nothing in this module acts on its own classification without the caller deciding to."""
    import inspect
    src = inspect.getsource(classify_hypothesis)
    assert "preregister" not in src and "submit" not in src  # classification never itself triggers a rerun


# ================================================================== research memory
def test_memory_records_hypotheses_idempotently_and_indexes_outcomes(tmp_path):
    mem = ResearchMemory(tmp_path / "memory.jsonl")
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    h = StructuredHypothesis(statement="unique statement one", **kw)
    assert mem.record_hypothesis(h) is True
    assert mem.record_hypothesis(h) is False  # idempotent: the same hypothesis_id is not recorded twice
    assert len(mem.hypotheses()) == 1
    mem.record_outcome(h.hypothesis_id, "EXP-abc123", "PREREGISTERED", "drafted from drift")
    assert len(mem.outcomes(h.hypothesis_id)) == 1 and mem.outcomes("EXP-nonexistent") == []


def test_find_similar_uses_both_memory_and_the_experiment_registry(tmp_path):
    mem = ResearchMemory(tmp_path / "memory.jsonl")
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    prior = StructuredHypothesis(statement="momentum drift on SPY should be re-tested for robustness", **kw)
    mem.record_hypothesis(prior)
    new = StructuredHypothesis(statement="momentum drift on SPY should be re-tested for robustness", **kw)
    assert mem.find_similar(new) == "DUPLICATE"


# ================================================================== experiment drafting and prerequisite validation
def _design(tmp_path) -> ResearchDesign:
    from apex.research_lab.spec import AcceptanceCriteria, StatisticalPlan, WalkForwardSpec
    return ResearchDesign(dataset=dataset_definition(), research_period=RESEARCH, validation_period=VALIDATION,
                          baseline=arm("baseline"), challenger=arm("challenger", challenger_models()), walk_forward=WalkForwardSpec(initial_train=504, validation=126, test=63, step=63, embargo=5),
                          acceptance=AcceptanceCriteria(min_test_observations=200, min_trades=5, min_oos_observations=50),
                          statistics=StatisticalPlan(bootstrap_n=100, permutation_n=100, placebo_n=50, experiment_family_id="FAM-P14"),
                          config_version="cfg-1", code_version="test-code-v1")


def test_draft_experiment_assembles_a_real_valid_experimentspec_and_records_the_hypothesis(tmp_path):
    from apex.research_lab.common import ExperimentType
    mem = ResearchMemory(tmp_path / "memory.jsonl")
    factory = ResearchFactory(mem)
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    h = StructuredHypothesis(statement="A momentum edge on SPY warrants a fresh walk-forward test", **kw)
    spec = factory.draft_experiment(h, _design(tmp_path), strategy_id="APEX-V1", parent_strategy_version="APEX-V1", candidate_model_version="cand-p14-1",
                                    experiment_type=ExperimentType.MODEL_TEST)
    assert spec.hypothesis == h.statement and spec.description == h.motivation
    assert mem.hypotheses() and mem.hypotheses()[0]["hypothesis_id"] == h.hypothesis_id


def test_prerequisites_catch_a_leakage_problem_the_same_way_preregister_itself_would(tmp_path):
    mem = ResearchMemory(tmp_path / "memory.jsonl")
    factory = ResearchFactory(mem)
    bad_design = dataclasses.replace(_design(tmp_path), research_period=VALIDATION, validation_period=RESEARCH)  # swapped: TRAINING now starts after VALIDATION ends
    from apex.research_lab.common import ExperimentType
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    h = StructuredHypothesis(statement="a bad period spec", **kw)
    spec = factory.draft_experiment(h, bad_design, strategy_id="APEX-V1", parent_strategy_version="APEX-V1", candidate_model_version="cand-p14-2",
                                    experiment_type=ExperimentType.MODEL_TEST)
    problems = factory.validate_prerequisites(spec)
    assert problems  # the same period-ordering problem preregister() would refuse


def test_submit_requires_a_named_human_and_actually_preregisters_through_the_real_registry(tmp_path):
    from apex.research_lab.common import ExperimentType
    ctx = make_ctx(tmp_path)
    mem = ResearchMemory(tmp_path / "memory.jsonl")
    factory = ResearchFactory(mem)
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    h = StructuredHypothesis(statement="A momentum edge on SPY warrants a fresh walk-forward test", **kw)
    spec = factory.draft_experiment(h, _design(tmp_path), strategy_id="APEX-V1", parent_strategy_version="APEX-V1", candidate_model_version="cand-p14-3",
                                    experiment_type=ExperimentType.MODEL_TEST)
    with pytest.raises(HypothesisError, match="named human"):
        factory.submit(spec, "", ctx.experiments)
    exp = factory.submit(spec, "a real researcher", ctx.experiments)
    assert exp.created_by == "a real researcher" and exp.hypothesis == h.statement
    assert mem.outcomes(h.hypothesis_id) and mem.outcomes(h.hypothesis_id)[0]["experiment_id"] == exp.experiment_id
    # re-submitting an identical spec is idempotent (the registry's own guarantee), not a new experiment
    again = factory.submit(spec, "a real researcher", ctx.experiments)
    assert again.experiment_id == exp.experiment_id


def test_submit_refuses_a_spec_with_failing_prerequisites_before_ever_touching_the_registry(tmp_path):
    from apex.research_lab.common import ExperimentType
    ctx = make_ctx(tmp_path)
    mem = ResearchMemory(tmp_path / "memory.jsonl")
    factory = ResearchFactory(mem)
    bad_design = dataclasses.replace(_design(tmp_path), research_period=VALIDATION, validation_period=RESEARCH)
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    h = StructuredHypothesis(statement="a bad period spec, refused", **kw)
    spec = factory.draft_experiment(h, bad_design, strategy_id="APEX-V1", parent_strategy_version="APEX-V1", candidate_model_version="cand-p14-4",
                                    experiment_type=ExperimentType.MODEL_TEST)
    with pytest.raises(HypothesisError, match="prerequisites failed"):
        factory.submit(spec, "a real researcher", ctx.experiments)
    assert ctx.experiments.all() == []  # nothing reached the registry


def test_submit_cannot_bypass_an_oos_lock(tmp_path):
    from apex.research_lab.common import ExperimentType
    ctx = make_ctx(tmp_path)
    universe = dataset_definition().asset_universe
    ctx.oos_locks.lock(VALIDATION, universe, "governance", "locked for testing")
    mem = ResearchMemory(tmp_path / "memory.jsonl")
    factory = ResearchFactory(mem)
    kw = dict(motivation="m", expected_mechanism="e", what_data="d", what_population="p", what_outcome="o", how_measured="h")
    h = StructuredHypothesis(statement="tries to fit on a locked window", **kw)
    spec = factory.draft_experiment(h, _design(tmp_path), strategy_id="APEX-V1", parent_strategy_version="APEX-V1", candidate_model_version="cand-p14-5",
                                    experiment_type=ExperimentType.MODEL_TEST)
    problems = factory.validate_prerequisites(spec, oos_locks=ctx.oos_locks)
    assert problems  # the factory's own prerequisite check catches it ...
    with pytest.raises((HypothesisError, OOSLockedError, GovernanceError)):
        factory.submit(spec, "a real researcher", ctx.experiments)  # ... and preregister() itself would refuse it regardless


# ================================================================== scheduling
def test_schedule_decision_covers_close_new_data_drift_and_resource_safety():
    assert research_schedule_decision("RUNNING", 1, 0).should_run is False
    assert research_schedule_decision("CLOSED", 0, 0).should_run is False
    assert research_schedule_decision("CLOSED", 1, 0).should_run is True
    assert research_schedule_decision("CLOSED", 0, 1).should_run is True
    d = research_schedule_decision("CLOSED", 5, 5, resource_concerns=("storage_bytes: GROWTH_ACCELERATING",))
    assert d.should_run is False and "resource concerns" in d.reason
    assert isinstance(d, ScheduleDecision)


# ================================================================== safety
def test_the_research_factory_cannot_reach_model_activation_or_order_submission():
    assert SA.research_factory_cannot_activate_models(ROOT) == []
    assert "research_factory_cannot_activate_models" in SA.full_audit(ROOT)


def test_full_audit_still_reports_no_live_brokerage_path_with_phase_14_added():
    assert SA.live_order_submission_possible(ROOT) is False
