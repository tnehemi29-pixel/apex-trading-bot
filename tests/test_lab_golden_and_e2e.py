"""Golden experiment (regression fixture, spec section 38) and the complete
deterministic end-to-end research-to-activation scenario (section 39)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex.intraday.portfolio_engine import PortfolioEngine
from apex.performance.common import PerformanceConfig
from apex.research_lab import performance_drift as pdrift
from apex.research_lab import promotion as pm
from apex.research_lab import run_store as rs
from apex.research_lab.common import DecisionState, ExperimentStatus, ModelState, TaskStatus, TriggerType
from apex.research_lab.drift import ResearchEventStore
from apex.research_lab.lineage import build_lineage, candidate_lineage
from apex.research_lab.manifest import ManifestGuard
from apex.research_lab.reproducibility import check_reproducibility
from apex.research_lab.runner import ResearchRunner
from apex.research_lab.triggers import ResearchPlaybook, ResearchQueue, trigger_from_event
from apex.research_lab.worker import ResearchWorker
from tests.lab_fixtures import CODE_VERSION, bootstrap_v1, run_experiment, setup_lab, supported_spec, trending_source
from tests.lab_flow import feed_shadow, start_shadow
from tests.perf_frames import LOW_CFG, daily_states, evaluate
from tests.perf_sim import START, Sim, market, obs

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "golden_experiment.json").read_text())


# ================================================================== golden experiment
@pytest.fixture(scope="module")
def golden_run(tmp_path_factory):
    ctx = setup_lab(tmp_path_factory.mktemp("golden"))
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    return ctx, exp, runner, out


def _stage(ctx, exp, name):
    return rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_stage(name)


def test_golden_identity_and_decision(golden_run):
    ctx, exp, runner, out = golden_run
    assert exp.experiment_id == GOLDEN["experiment_id"] and exp.preregistration_hash == GOLDEN["preregistration_hash"]
    assert out.status == ExperimentStatus.COMPLETED and out.decision.value == GOLDEN["decision"]
    d = _stage(ctx, exp, rs.STAGE_DECISION)
    assert d["sufficiency"]["ok"] is GOLDEN["sufficiency_ok"] and {c["name"]: c["passed"] for c in d["criteria"]} == GOLDEN["criteria"]


@pytest.mark.parametrize("arm", ["baseline", "challenger"])
def test_golden_walk_forward_metrics(golden_run, arm):
    ctx, exp, runner, out = golden_run
    got = _stage(ctx, exp, rs.STAGE_COMPARISON)[arm]
    for k, v in GOLDEN[arm].items():
        assert got[k] == pytest.approx(v, abs=1e-6), (arm, k)
    assert got["trade_count"] == GOLDEN[arm]["trade_count"] and got["fold_count"] == GOLDEN[arm]["fold_count"]  # exact structure


def test_golden_oos_and_statistics(golden_run):
    ctx, exp, runner, out = golden_run
    oos = _stage(ctx, exp, rs.STAGE_OOS)
    for a in ("baseline", "challenger"):
        assert oos[a]["n_obs"] == GOLDEN["oos"][a]["n_obs"] and oos[a]["trade_count"] == GOLDEN["oos"][a]["trade_count"]
        assert oos[a]["net_return"] == pytest.approx(GOLDEN["oos"][a]["net_return"], abs=1e-6)
    s = _stage(ctx, exp, rs.STAGE_STATISTICS)
    assert s["permutation"]["values"]["p_value"] == pytest.approx(GOLDEN["statistics"]["permutation_p"], abs=1e-6)
    assert s["correction"]["adjusted_p"] == pytest.approx(GOLDEN["statistics"]["adjusted_p"], abs=1e-6) and s["family_size_at_preregistration"] == GOLDEN["statistics"]["family_size"]


def test_golden_promotion_outcome(golden_run):
    ctx, exp, runner, out = golden_run
    assert ctx.versions.get(exp.spec.candidate_model_version).state.value == GOLDEN["promotion_outcome"]["candidate_state_after_run"]
    gate = pm.evaluate_gate(ctx, exp.experiment_id, exp.spec.candidate_model_version)
    assert next(c for c in gate.checks if c.name == "decision_acceptable").passed is GOLDEN["promotion_outcome"]["decision_acceptable"]
    assert set(gate.failed()) == {"reproducible", "shadow_period_complete"}  # everything else is satisfied by the run itself; these need explicit follow-up steps


def test_golden_run_is_repeatable_bit_for_bit(golden_run, tmp_path):
    ctx, exp, runner, out = golden_run
    ctx2 = setup_lab(tmp_path)
    exp2, runner2, out2 = run_experiment(ctx2, supported_spec(), trending_source())
    assert (out2.result_hash, exp2.experiment_id) == (out.result_hash, exp.experiment_id)


def test_the_report_separates_observed_results_interpretation_and_limitations(golden_run):
    ctx, exp, runner, out = golden_run
    text = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id).read_text("report.md")
    for h in ("Experiment ID", "Hypothesis", "Preregistration", "Dataset", "Universe", "Feature Set", "Model", "Training Period", "Validation Period", "OOS Period", "Baseline",
              "Challenger", "Walk-Forward Results", "Cost Results", "Statistical Results", "Robustness Results", "Drift Context", "Concentration", "Limitations", "Decision Status",
              "Artifact Hash", "Code Version"):
        assert f"## {h}" in text, h
    assert "**OBSERVED RESULT" in text and "**INTERPRETATION:**" in text and "**LIMITATION:**" in text
    assert "not a recommendation to trade" in text and text.count("| challenger |") >= 16
    for banned in ("outperform", "should be promoted", "recommend promoting", "guaranteed"):
        assert banned not in text.lower()
    assert "nan" not in text.lower().split() and "inf" not in text.lower().split()


def test_experiment_family_lineage_and_prior_research_references(golden_run):
    ctx, exp, runner, out = golden_run
    g = build_lineage(ctx)
    assert g.parents(f"model:{exp.spec.candidate_model_version}", "experiment_id") == [f"experiment:{exp.experiment_id}"]
    assert "research:research/2021_2024_oos_validation_report.md" in g.nodes  # references old research; never rewrites it
    cl = candidate_lineage(ctx, exp.spec.candidate_model_version)
    assert cl["experiment_id"] == exp.experiment_id and cl["state"] == "VALIDATED"


# ================================================================== end to end
def test_end_to_end_drift_to_frozen_active_v2_with_the_paper_portfolio_untouched_until_approval(tmp_path):
    ctx = setup_lab(tmp_path / "lab")
    bootstrap_v1(ctx)  # ---- Active Model V1 (FROZEN_ACTIVE)
    v1_manifest = ctx.manifests.load_active("APEX-V1")
    assert v1_manifest.model_version == "v1-model" and ctx.versions.active_version("APEX-V1").model_version == "v1-model"

    # the paper engine trades under the V1 manifest
    paper = Sim(tmp_path / "paper")
    paper.engine = PortfolioEngine(initial_cash=100_000.0, risk_limits=paper.engine.risk_engine.limits, active_manifest=v1_manifest)
    for i in range(3):
        t = START + pd.Timedelta(minutes=5 * i)
        paper.engine.process_cycle([obs("SPY", 0.6, t, model="v1-model")], {"SPY": market("SPY", 500.0 + i, t)}, t)
    paper_state = lambda: (paper.engine.ledger.cash, dict(paper.engine.ledger.positions), len(paper.engine.order_history))  # noqa: E731
    paper_before = paper_state()
    assert paper.engine.position_registry.open_positions()

    # ---- Performance drift detected (Phase 7 engine on the prospective paper record vs the OOS baseline)
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0.001, 0.004, 45), rng.normal(-0.004, 0.004, 21)])
    perf = evaluate({"portfolio_states": daily_states(list(100_000 * np.cumprod(1 + r))), "position_snapshots": pd.DataFrame(), "trade_ledger": pd.DataFrame(),
                     "closed_trades": pd.DataFrame()}, PerformanceConfig(metrics=LOW_CFG.metrics, bootstrap_resamples=50), benchmark=False)
    baseline = pdrift.baseline_from_returns("OOS 2022-07..2023-06", pd.Series(rng.normal(0.001, 0.004, 250)))
    drift_events = pdrift.detect_performance_drift(perf, baseline)
    ret_event = next(e for e in drift_events if e.metric == "rolling_return")
    assert ret_event.severity == "HIGH" and ret_event.direction == "ADVERSE"
    research_event = pdrift.performance_event_to_research_event(ret_event, ctx.clock().isoformat())
    assert ResearchEventStore(ctx.root / "research_events.jsonl", ctx.clock).record(research_event)

    # ---- Research task created (a trigger may create a task; it cannot touch the strategy)
    queue = ResearchQueue(ctx.root / "research_queue.jsonl", ctx.clock)
    task = queue.enqueue(trigger_from_event(research_event))
    assert task.status == TaskStatus.QUEUED and task.trigger_type == "PERFORMANCE_DRIFT"
    assert ctx.manifests.load_active("APEX-V1") == v1_manifest and paper_state() == paper_before

    # ---- Experiment registered, preregistration frozen, dataset built, leakage checked, baseline/challenger/walk-forward/OOS/robustness/report
    source = trending_source()
    playbook = ResearchPlaybook()
    playbook.register(TriggerType.PERFORMANCE_DRIFT, lambda t: supported_spec())
    worker = ResearchWorker(ResearchRunner(ctx, source, CODE_VERSION), queue, playbook)
    res = worker.process_next()
    exp = ctx.experiments.get(res.outcome.experiment_id)
    assert exp.status == ExperimentStatus.COMPLETED and exp.decision == DecisionState.SUPPORTED and queue.get(task.task_id).status == TaskStatus.COMPLETED
    store = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id)
    assert store.completed_stages() == sorted([rs.STAGE_PREREG, rs.STAGE_OOS_LOCK, rs.STAGE_DATASET, rs.STAGE_LEAKAGE, rs.STAGE_BASELINE, rs.STAGE_CHALLENGER, rs.STAGE_SELECTION,
                                               rs.STAGE_FINAL_FIT, rs.STAGE_OOS, rs.STAGE_ROBUSTNESS, rs.STAGE_STATISTICS, rs.STAGE_COMPARISON, rs.STAGE_DECISION, rs.STAGE_REPORT])
    assert store.read_stage(rs.STAGE_LEAKAGE)["passed"] and store.read_text("report.md")
    cand = exp.spec.candidate_model_version
    assert ctx.versions.get(cand).state == ModelState.VALIDATED
    assert ctx.manifests.load_active("APEX-V1") == v1_manifest and paper_state() == paper_before  # research finished; the paper portfolio still has not changed

    # ---- Reproducibility verified, then Shadow: hypothetical only, separate portfolio
    assert check_reproducibility(worker.runner, exp.experiment_id).verdict == "REPRODUCIBLE"
    start_shadow(ctx, exp)
    feed_shadow(ctx, exp, worker.runner, source, n=4)
    assert ctx.shadow.observation_count(cand) == 8 and {r["portfolio_type"] for r in ctx.shadow.load_ledger(cand)} == {"SHADOW"}
    assert paper_state() == paper_before and ctx.versions.active_version("APEX-V1").model_version == "v1-model"

    # while SHADOW / pending, the candidate's own signals still cannot move the paper portfolio
    t = START + pd.Timedelta(minutes=30)
    r_cycle = paper.engine.process_cycle([obs("IWM", 0.9, t, model=cand)], {"SPY": market("SPY", 503.0, t), "IWM": market("IWM", 200.0, t)}, t)
    assert [o.model_version for o in r_cycle.rejected_observations] == [cand] and "IWM" not in paper.engine.ledger.positions

    # ---- Promotion pending (gate passed) ... but nothing is active yet
    gate = pm.request_promotion(ctx, exp.experiment_id, cand, "gate-bot")
    assert gate.passed and ctx.versions.get(cand).state == ModelState.PROMOTION_PENDING
    assert ctx.manifests.load_active("APEX-V1") == v1_manifest and ctx.versions.active_version("APEX-V1").model_version == "v1-model"
    with pytest.raises(Exception):
        pm.approve(ctx, cand, "research_runner", "auto", "cfg-1", "APEX-V2", exp.experiment_id)  # automated actors cannot approve
    assert ctx.versions.get(cand).state == ModelState.PROMOTION_PENDING

    # ---- Explicit approval -> Frozen Active V2
    event = pm.approve(ctx, cand, "nehemiah", "met every preregistered criterion; shadow period clean", "cfg-1", "APEX-V2", exp.experiment_id)
    v2 = ctx.manifests.load_active("APEX-V1")
    assert v2.model_version == cand and v2.strategy_version == "APEX-V2" and ctx.versions.get(cand).state == ModelState.FROZEN_ACTIVE
    assert ctx.versions.get("v1-model").state == ModelState.SUPERSEDED and event.previous_active_version == "v1-model" and event.experiment_id == exp.experiment_id
    assert [h.kind for h in ctx.manifests.history("APEX-V1")] == ["BASELINE", "PROMOTION"] and ctx.manifests.verify_chain()

    # the paper portfolio changed only through the activation: the old engine is untouched; a NEW engine on the V2 manifest accepts V2 signals only
    assert paper_state() == paper_before and paper.engine.manifest_guard.manifest == v1_manifest
    guard = ManifestGuard(v2)
    assert guard.allows("APEX-V2", cand) and not guard.allows("APEX-V1", "v1-model")
    engine_v2 = PortfolioEngine(initial_cash=100_000.0, risk_limits=paper.engine.risk_engine.limits, active_manifest=v2)
    for i in range(2):
        t = START + pd.Timedelta(days=1, minutes=5 * i)
        rr = engine_v2.process_cycle([obs("SPY", 0.6, t, model=cand, strategy="APEX-V2"), obs("IWM", 0.6, t, model="v1-model", strategy="APEX-V1")],
                                     {"SPY": market("SPY", 500.0, t), "IWM": market("IWM", 200.0, t)}, t)
    assert [p.ticker for p in engine_v2.position_registry.open_positions()] == ["SPY"] and [o.model_version for o in rr.rejected_observations] == ["v1-model"]

    # ---- Provenance: lineage, version attribution, rollback available and history preserved
    lin = candidate_lineage(ctx, cand)
    assert lin["experiment_id"] == exp.experiment_id and "model:v1-model" in lin["ancestors"] and lin["state"] == "FROZEN_ACTIVE"
    assert ctx.manifests.version_at("APEX-V1", pd.Timestamp(v1_manifest.activated_at) + pd.Timedelta(milliseconds=1)) == "v1-model"
    pm.rollback(ctx, "APEX-V1", "v1-model", "nehemiah", "verification of the rollback path", "cfg-1")
    assert ctx.manifests.load_active("APEX-V1").model_version == "v1-model" and [h.kind for h in ctx.manifests.history("APEX-V1")] == ["BASELINE", "PROMOTION", "ROLLBACK"]
    assert ctx.versions.get(cand).state == ModelState.SUPERSEDED and ctx.versions.get(cand).was_ever(ModelState.FROZEN_ACTIVE)
