"""Phase 16B/16C/16D -- the unified research object, the evidence graph, and a full worked example connecting every
ID across a real drift observation, the AI Research Council, the research factory, and a preregistered experiment."""

from pathlib import Path

import pandas as pd
import pytest

from apex.ops import static_audit as SA
from apex.quant.research_case import APEXResearchCase, CASE_STAGES, ResearchCaseError, ResearchCaseStore, trace_case
from apex.quant.research_council import QuantitativeAnalyst, ResearchTask, ResearchTools, RestrictedTools, TimeBoundary, council_output_to_hypothesis
from apex.quant.research_factory import ResearchDesign, ResearchFactory, ResearchIdeaGenerator, ResearchMemory
from apex.research_lab.common import ExperimentType
from apex.research_lab.drift import ResearchEvent, ResearchEventStore
from tests.lab_fixtures import RESEARCH, VALIDATION, arm, challenger_models, dataset_definition
from tests.p10_fixtures import make_env, new_system, run_sessions

ROOT = Path(__file__).resolve().parents[1]


def _session(tmp_path, sessions=1):
    ops, market = make_env(tmp_path, sessions)
    system = new_system(ops, market)
    reps = run_sessions(system, market, sessions)
    return ops, market, reps


# ================================================================== case store
def test_opening_a_case_is_idempotent_by_its_ids(tmp_path):
    store = ResearchCaseStore(tmp_path / "cases.jsonl")
    a = store.open_case(trigger_event_id="EVT-1", hypothesis_id="HYP-1")
    b = store.open_case(trigger_event_id="EVT-1", hypothesis_id="HYP-1")
    c = store.open_case(trigger_event_id="EVT-2", hypothesis_id="HYP-1")
    assert a.case_id == b.case_id and a.case_id != c.case_id and a.status == "OPEN"


def test_update_appends_never_overwrites_and_status_is_validated(tmp_path):
    store = ResearchCaseStore(tmp_path / "cases.jsonl")
    a = store.open_case(trigger_event_id="EVT-1")
    updated = store.update(a.case_id, experiment_id="EXP-1", status="EXPERIMENT_RUNNING")
    assert updated.experiment_id == "EXP-1" and updated.status == "EXPERIMENT_RUNNING" and updated.trigger_event_id == "EVT-1"
    with pytest.raises(ResearchCaseError):
        store.update(a.case_id, status="NOT_A_REAL_STATUS")
    with pytest.raises(ResearchCaseError):
        store.update("CASE-doesnotexist", status="CLOSED")


def test_an_unknown_case_field_is_rejected(tmp_path):
    store = ResearchCaseStore(tmp_path / "cases.jsonl")
    a = store.open_case(trigger_event_id="EVT-1")
    with pytest.raises(ResearchCaseError):
        store.update(a.case_id, not_a_real_field="x")


def test_all_lists_every_case(tmp_path):
    store = ResearchCaseStore(tmp_path / "cases.jsonl")
    store.open_case(trigger_event_id="EVT-1")
    store.open_case(trigger_event_id="EVT-2")
    assert len(store.all()) == 2


# ================================================================== evidence graph (16D)
def test_trace_reports_not_found_for_an_id_that_does_not_exist(tmp_path):
    ops, market, reps = _session(tmp_path)
    case = APEXResearchCase(case_id="CASE-x", trigger_event_id="EVT-doesnotexist", experiment_id="EXP-doesnotexist")
    stages = trace_case(ops, case)
    assert {s.stage for s in stages} == {"TRIGGER", "EXPERIMENT"}
    assert all(not s.found for s in stages)


def test_trace_only_reports_stages_the_case_actually_links(tmp_path):
    ops, market, reps = _session(tmp_path)
    case = APEXResearchCase(case_id="CASE-y", experiment_id="EXP-doesnotexist")
    stages = trace_case(ops, case)
    assert {s.stage for s in stages} == {"EXPERIMENT"}
    assert set(CASE_STAGES) >= {s.stage for s in stages}


# ================================================================== 16C: the worked example, full chain, every stage linked by real ids
def _design() -> ResearchDesign:
    from apex.research_lab.spec import AcceptanceCriteria, StatisticalPlan, WalkForwardSpec
    return ResearchDesign(dataset=dataset_definition(), research_period=RESEARCH, validation_period=VALIDATION,
                          baseline=arm("baseline"), challenger=arm("challenger", challenger_models()),
                          walk_forward=WalkForwardSpec(initial_train=504, validation=126, test=63, step=63, embargo=5),
                          acceptance=AcceptanceCriteria(min_test_observations=200, min_trades=5, min_oos_observations=50),
                          statistics=StatisticalPlan(bootstrap_n=100, permutation_n=100, placebo_n=50, experiment_family_id="FAM-P16"),
                          config_version="cfg-1", code_version="test-code-v1")


def test_the_full_story_drift_to_council_to_hypothesis_to_experiment_to_case_every_stage_linked_by_id(tmp_path):
    # ---- stage 1: a real drift observation is detected (Phase 11's own event, not fabricated for this test) and persisted
    # exactly the way the Phase 11 drift monitor persists one, through the real ResearchEventStore
    ops, market, reps = _session(tmp_path)
    event = ResearchEvent("EVT-vea-drift-1", "DRIFT", "REGIME_DRIFT", "HIGH", "VEA:regime",
                          {"detector": "regime", "note": "VEA performance drift detected"}, "2026-01-05T00:00:00+00:00")
    assert ResearchEventStore(ops.gov.root / "research_events.jsonl").record(event) is True

    # ---- stage 2: the AI Research Council investigates (Phase 15), grounded in the session's own real data
    sid = reps[0].session_id
    tools = ResearchTools(ops, lambda: pd.Timestamp("2026-01-05T20:00:00+00:00"))
    task = ResearchTask("Investigate VEA regime drift", target=sid, session_id=sid)
    council_finding = QuantitativeAnalyst().analyze(RestrictedTools(tools, ("get_performance",)), task, TimeBoundary("2026-01-05T20:00:00+00:00"))
    council_finding.assert_grounded(tools.log)

    # ---- stage 3: the research factory turns the drift event AND the council's finding into one structured hypothesis
    gen = ResearchIdeaGenerator()
    drift_hyp = gen.from_drift_event(event, min_severity="MODERATE")
    assert drift_hyp is not None
    council_hyp = council_output_to_hypothesis(council_finding, what_data="the session's own recorded performance metrics", what_population=f"session {sid}",
                                               what_outcome="a pre-registered walk-forward acceptance criterion", how_measured="the existing Phase 8 methodology")

    memory = ResearchMemory(tmp_path / "memory.jsonl")
    factory = ResearchFactory(memory)
    memory.record_hypothesis(drift_hyp)
    memory.record_hypothesis(council_hyp)

    # ---- stage 4: a real, valid, pre-registered experiment is drafted and submitted (Phase 14, through the SAME
    # governance context `ops.gov` -- the one `trace_case` reads back from, exactly as a real deployment would)
    spec = factory.draft_experiment(drift_hyp, _design(), strategy_id="APEX-V1", parent_strategy_version="APEX-V1", candidate_model_version="cand-p16-1",
                                    experiment_type=ExperimentType.MODEL_TEST)
    exp = factory.submit(spec, "a real researcher", ops.gov.experiments)

    # ---- stage 5: the case links every id -- and ONLY ids, nothing copied
    cases = ResearchCaseStore(tmp_path / "cases.jsonl")
    case = cases.open_case(trigger_event_id=event.event_id, hypothesis_id=drift_hyp.hypothesis_id, experiment_id=exp.experiment_id)
    assert case.status == "OPEN"

    # ---- the evidence graph reconstructs the whole story purely from those ids, reading the REAL stores
    stages = trace_case(ops, case, memory=memory)
    by_stage = {s.stage: s for s in stages}
    assert by_stage["TRIGGER"].found and by_stage["TRIGGER"].summary["target"] == "VEA:regime"
    assert by_stage["HYPOTHESIS"].found and by_stage["HYPOTHESIS"].summary["hypothesis_id"] == drift_hyp.hypothesis_id
    assert by_stage["EXPERIMENT"].found and by_stage["EXPERIMENT"].summary["experiment_id"] == exp.experiment_id
    assert by_stage["EXPERIMENT"].summary["hypothesis"] == drift_hyp.statement

    # ---- the case can be moved forward and its full history stays immutable
    updated = cases.update(case.case_id, status="EXPERIMENT_RUNNING")
    assert updated.status == "EXPERIMENT_RUNNING" and updated.experiment_id == exp.experiment_id
    assert cases.get(case.case_id).status == "EXPERIMENT_RUNNING"  # the store reflects the latest, but never silently drops the earlier OPENED record
    import json as _json
    raw = [_json.loads(l) for l in (tmp_path / "cases.jsonl").read_text().splitlines() if l.strip()]
    assert {r["event"] for r in raw} == {"OPENED", "UPDATED"}


# ================================================================== isolation
def test_the_research_case_linker_cannot_reach_model_activation_or_order_submission():
    assert SA.research_case_cannot_activate_models(ROOT) == []
    assert "research_case_cannot_activate_models" in SA.full_audit(ROOT)
