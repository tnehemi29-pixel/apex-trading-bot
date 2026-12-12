"""Restart safety, interrupted/partial experiments, corruption, resource controls,
reproducibility and the research worker (spec sections 19-20, 27, 34, 37 'Recovery')."""

import json

import pandas as pd
import pytest

from apex.research_lab import run_store as rs
from apex.research_lab import runner as runner_mod
from apex.research_lab.common import (
    DecisionState, ExperimentStatus, ExperimentType, IntegrityError, ResourceLimitExceeded, TaskStatus, TriggerType,
)
from apex.research_lab.drift import ResearchEvent
from apex.research_lab.reproducibility import check_reproducibility, integrity_hash
from apex.research_lab.resources import Budget
from apex.research_lab.runner import ResearchRunner
from apex.research_lab.spec import ResourceLimits
from apex.research_lab.triggers import ResearchPlaybook, ResearchQueue, trigger_from_event
from apex.research_lab.worker import ResearchWorker
from tests.lab_fixtures import CODE_VERSION, arm, make_ctx, make_source, make_spec, run_experiment, setup_lab, supported_spec, trending_source


def _store(ctx, exp):
    return rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id)


# ------------------------------------------------------------------ determinism / restart
def test_two_independent_runs_of_the_same_specification_give_identical_results(tmp_path):
    outs = []
    for name in ("a", "b"):
        ctx = setup_lab(tmp_path / name)
        exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
        outs.append((exp.experiment_id, out.result_hash, _store(ctx, exp).stage_hash(rs.STAGE_FINAL_FIT)))
    assert outs[0] == outs[1] and outs[0][1]


def test_rerunning_a_completed_experiment_returns_the_stored_outcome_without_recomputing(tmp_path, monkeypatch):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    monkeypatch.setattr(runner_mod, "run_asset_walk_forward", lambda *a, **k: pytest.fail("must not recompute"))
    again = runner.run(exp.experiment_id)
    assert again.status == ExperimentStatus.COMPLETED and again.result_hash == out.result_hash and again.decision == out.decision


def test_hard_crash_mid_run_resumes_from_verified_checkpoints(tmp_path, monkeypatch):
    ctx = setup_lab(tmp_path)
    exp = ctx.experiments.preregister(supported_spec(), "x")
    src = trending_source()
    crashing = ResearchRunner(ctx, src, CODE_VERSION)
    monkeypatch.setattr(crashing, "_robustness", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))  # the process is killed here
    with pytest.raises(KeyboardInterrupt):
        crashing.run(exp.experiment_id)
    assert ctx.experiments.get(exp.experiment_id).status == ExperimentStatus.RUNNING  # a real crash leaves it RUNNING
    store = _store(ctx, exp)
    done = store.completed_stages()
    assert rs.STAGE_OOS in done and rs.STAGE_ROBUSTNESS not in done
    before = {s: store.stage_hash(s) for s in done}
    calls = []
    real = runner_mod.run_asset_walk_forward
    monkeypatch.setattr(runner_mod, "run_asset_walk_forward", lambda *a, **k: calls.append(1) or real(*a, **k))
    out = ResearchRunner(ctx, src, CODE_VERSION).run(exp.experiment_id)  # a fresh process picks it up
    assert out.status == ExperimentStatus.COMPLETED and calls == []  # walk-forward was NOT recomputed
    assert all(store.stage_hash(s) == h for s, h in before.items())  # completed stages untouched
    clean = setup_lab(tmp_path / "clean")
    assert run_experiment(clean, supported_spec(), src)[2].result_hash == out.result_hash  # resumed result == uninterrupted result


def test_failure_produces_a_structured_partial_record_and_can_be_retried(tmp_path, monkeypatch):
    ctx = setup_lab(tmp_path)
    exp = ctx.experiments.preregister(supported_spec(), "x")
    src = trending_source()
    flaky = ResearchRunner(ctx, src, CODE_VERSION)
    monkeypatch.setattr(flaky, "_statistics", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("numerical blow-up")))
    out = flaky.run(exp.experiment_id)
    assert out.status == ExperimentStatus.FAILED and out.decision is None
    f = out.failure
    assert f["error_type"] == "RuntimeError" and "numerical blow-up" in f["message"] and f["partial"] is True and f["code"] == "ERROR"
    assert rs.STAGE_OOS in f["completed_stages"] and rs.STAGE_STATISTICS not in f["completed_stages"]
    assert ctx.experiments.get(exp.experiment_id).status == ExperimentStatus.FAILED and _store(ctx, exp).read_stage("failure")["message"]
    ok = ResearchRunner(ctx, src, CODE_VERSION).run(exp.experiment_id)  # retry with healthy code
    assert ok.status == ExperimentStatus.COMPLETED and ok.decision == DecisionState.SUPPORTED


def test_corrupted_checkpoint_is_detected_and_recomputed_to_the_same_output(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    store = _store(ctx, exp)
    good = store.stage_hash(rs.STAGE_BASELINE)
    (store.dir / f"{rs.STAGE_BASELINE}.json").write_text('{"stage": "x", "output": {"tampered": 1}, "output_hash": "deadbeef"}')
    with pytest.raises(IntegrityError, match="hash check"):
        store.read_stage(rs.STAGE_BASELINE)
    assert store.try_read(rs.STAGE_BASELINE) is None and rs.STAGE_BASELINE not in store.completed_stages()
    (store.dir / f"{rs.STAGE_ROBUSTNESS}.tmp").write_text("{torn write")  # a leftover temp file from a crash is never read
    assert rs.STAGE_ROBUSTNESS in store.completed_stages()
    rebuilt = ResearchRunner(ctx, trending_source(), CODE_VERSION)
    # the experiment is COMPLETED, so drive the pipeline directly to recompute the damaged stage
    from apex.research_lab.resources import Budget as B
    rebuilt._model_comparison(ctx.experiments.get(exp.experiment_id), store, B(exp.spec.resources), mutate=False)
    assert store.stage_hash(rs.STAGE_BASELINE) == good


def test_artifact_corruption_during_a_resume_fails_the_experiment_visibly(tmp_path, monkeypatch):
    ctx = setup_lab(tmp_path)
    exp = ctx.experiments.preregister(supported_spec(), "x")
    src = trending_source()
    r1 = ResearchRunner(ctx, src, CODE_VERSION)
    monkeypatch.setattr(r1, "_robustness", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        r1.run(exp.experiment_id)
    ff = _store(ctx, exp).read_stage(rs.STAGE_FINAL_FIT)
    ctx.artifacts.path_for(ff["challenger_bundle_hash"]).write_text("{}")
    out = ResearchRunner(ctx, src, CODE_VERSION).run(exp.experiment_id)
    assert out.status == ExperimentStatus.FAILED and "corrupt" in out.failure["message"] and out.decision is None


def test_dataset_change_between_checkpoint_and_resume_is_refused(tmp_path, monkeypatch):
    ctx = setup_lab(tmp_path)
    exp = ctx.experiments.preregister(supported_spec(), "x")
    r1 = ResearchRunner(ctx, trending_source(), CODE_VERSION)
    monkeypatch.setattr(r1, "_robustness", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        r1.run(exp.experiment_id)
    changed = trending_source()
    changed.frames["AAA"].iloc[50, changed.frames["AAA"].columns.get_loc("volume")] += 7
    out = ResearchRunner(ctx, changed, CODE_VERSION).run(exp.experiment_id)
    assert out.status == ExperimentStatus.FAILED and "data_hash differs" in out.failure["message"]


# ------------------------------------------------------------------ resource controls / unsupported types
def test_runtime_limit_stops_a_runaway_job_with_a_structured_failure(tmp_path):
    ctx = setup_lab(tmp_path)
    spec = supported_spec(resources=ResourceLimits(max_runtime_seconds=0.0, max_candidate_count=10))
    exp, runner, out = run_experiment(ctx, spec, trending_source())
    assert out.status == ExperimentStatus.FAILED and out.failure["code"] == "RESOURCE_LIMIT" and "max_runtime_seconds" in out.failure["message"]


def test_dataset_size_limit_is_enforced(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(resources=ResourceLimits(max_dataset_rows=500, max_candidate_count=10)), trending_source())
    assert out.status == ExperimentStatus.FAILED and out.failure["code"] == "RESOURCE_LIMIT" and "max_dataset_rows" in out.failure["message"]


def test_memory_and_time_budget_unit_behaviour():
    t = [0.0]
    b = Budget(ResourceLimits(max_runtime_seconds=10, max_memory_mb=100), clock=lambda: t[0], memory_probe=lambda: 50.0)
    b.check("x")
    t[0] = 11
    with pytest.raises(ResourceLimitExceeded, match="max_runtime"):
        b.check("x")
    b2 = Budget(ResourceLimits(max_runtime_seconds=10, max_memory_mb=100), clock=lambda: 0.0, memory_probe=lambda: 500.0)
    with pytest.raises(ResourceLimitExceeded, match="max_memory"):
        b2.check("x")
    with pytest.raises(ResourceLimitExceeded):
        Budget(ResourceLimits(max_dataset_rows=10)).check_rows(11)


def test_candidate_count_limit_is_enforced_at_preregistration(tmp_path):
    from apex.research_lab.common import SpecError
    from apex.research_lab.spec import ModelSpec
    many = tuple(ModelSpec("MOMENTUM", {"lookback": 5 + i}) for i in range(30))
    with pytest.raises(SpecError, match="max_candidate_count"):
        make_ctx(tmp_path).experiments.preregister(make_spec(challenger=arm("c", many)), "x")


def test_unsupported_experiment_types_fail_visibly_and_custom_handlers_can_be_registered(tmp_path):
    ctx = setup_lab(tmp_path)
    spec = make_spec(experiment_type=ExperimentType.EXECUTION_TEST, challenger=arm("c", cost_bps=8.0), candidate_model_version="n/a-exec")
    exp, runner, out = run_experiment(ctx, spec, make_source())
    assert out.status == ExperimentStatus.FAILED and out.failure["code"] == "NO_HANDLER" and "EXECUTION_TEST" in out.failure["message"]
    seen = []

    def handler(exp, store, budget, mutate):
        seen.append(exp.experiment_id)
        return runner_mod.ResearchRunner._model_comparison(runner, exp, store, budget, mutate)
    runner2 = ResearchRunner(ctx, make_source(), CODE_VERSION, handlers={ExperimentType.EXECUTION_TEST: handler})
    assert runner2.run(exp.experiment_id).status == ExperimentStatus.COMPLETED and seen == [exp.experiment_id]


def test_supported_experiment_types_have_handlers(tmp_path):
    r = ResearchRunner(setup_lab(tmp_path), make_source(), "c")
    assert set(r.handlers) == {ExperimentType.FEATURE_TEST, ExperimentType.MODEL_TEST, ExperimentType.LABEL_TEST, ExperimentType.REGIME_TEST, ExperimentType.COST_SENSITIVITY,
                               ExperimentType.ROBUSTNESS_TEST, ExperimentType.ASSET_EXTENSION, ExperimentType.DRIFT_ANALYSIS}


@pytest.mark.parametrize("etype,chal_kw", [
    (ExperimentType.COST_SENSITIVITY, dict(cost_bps=12.0)),
    (ExperimentType.ROBUSTNESS_TEST, dict()),
])
def test_cost_and_robustness_experiments_run(tmp_path, etype, chal_kw):
    ctx = setup_lab(tmp_path)
    spec = make_spec(experiment_type=etype, challenger=arm("challenger", **chal_kw), candidate_model_version=f"cand-{etype.value.lower()}")
    exp, runner, out = run_experiment(ctx, spec, make_source())
    assert out.status == ExperimentStatus.COMPLETED


def test_drift_analysis_experiment_produces_research_events_only(tmp_path):
    ctx = setup_lab(tmp_path)
    src = make_source()
    for f in src.frames.values():  # inject a volatility regime shift into the validation window
        f.loc["2021-07-01":"2022-06-30", "close"] = f.loc["2021-07-01":"2022-06-30", "close"] * (1 + 0.04 * pd.Series(range(len(f.loc["2021-07-01":"2022-06-30"])), index=f.loc["2021-07-01":"2022-06-30"].index).pipe(lambda s: (s % 2) * 2 - 1))
        f["high"] = f[["open", "high", "close"]].max(axis=1) * 1.001
        f["low"] = f[["open", "low", "close"]].min(axis=1) * 0.999
    spec = make_spec(experiment_type=ExperimentType.DRIFT_ANALYSIS, challenger=arm("challenger"), candidate_model_version="n/a-drift", oos_period=None)
    exp, runner, out = run_experiment(ctx, spec, src)
    assert out.status == ExperimentStatus.COMPLETED and out.decision in (DecisionState.SUPPORTED, DecisionState.REJECTED, DecisionState.INCONCLUSIVE)
    st = _store(ctx, exp)
    assert st.has_stage(rs.STAGE_DRIFT) and not ctx.versions.exists("n/a-drift") and not ctx.artifacts.dir.exists()  # no model, no artifact
    events = runner.events.all()
    assert all(e["active_strategy_modified"] is False for e in events)
    if out.decision == DecisionState.SUPPORTED:
        assert events and any(e["trigger_type"] in ("REGIME_DRIFT", "LIQUIDITY_DRIFT", "FEATURE_DRIFT") for e in events)


# ------------------------------------------------------------------ reproducibility
def test_completed_experiment_is_reproducible(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    rep = check_reproducibility(runner, exp.experiment_id, deep=True)
    assert rep.verdict == "REPRODUCIBLE" and rep.reasons == [] and rep.rerun_result_hash == rep.result_hash == out.result_hash and rep.deep
    assert _store(ctx, exp).read_stage(rs.STAGE_REPRODUCIBILITY)["verdict"] == "REPRODUCIBLE"
    assert ctx.oos_locks.locks() == [] and ctx.experiments.get(exp.experiment_id).status == ExperimentStatus.COMPLETED  # the check itself changes nothing


def test_reproducibility_reports_a_changed_dataset(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    changed = trending_source()
    changed.frames["BBB"].iloc[200, changed.frames["BBB"].columns.get_loc("volume")] += 3
    rep = check_reproducibility(ResearchRunner(ctx, changed, CODE_VERSION), exp.experiment_id)
    assert rep.verdict == "NON_REPRODUCIBLE" and any(r.startswith("DATASET_CHANGED") for r in rep.reasons)


def test_reproducibility_reports_missing_or_corrupt_artifacts_and_modified_checkpoints(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    ff = _store(ctx, exp).read_stage(rs.STAGE_FINAL_FIT)
    ctx.artifacts.path_for(ff["challenger_bundle_hash"]).write_text("{}")
    assert any(r.startswith("ARTIFACT_MISSING_OR_CORRUPT") for r in check_reproducibility(runner, exp.experiment_id).reasons)
    ctx2 = setup_lab(tmp_path / "two")
    exp2, runner2, out2 = run_experiment(ctx2, supported_spec(), trending_source())
    p = _store(ctx2, exp2).dir / f"{rs.STAGE_DECISION}.json"
    d = json.loads(p.read_text())
    d["output"]["decision"] = "SUPPORTED"
    d["output"]["reason"] = "edited"
    d["output_hash"] = __import__("apex.research_lab.common", fromlist=["hash_of"]).hash_of(d["output"])
    p.write_text(json.dumps(d))  # a consistent-looking edit still changes the aggregate result hash
    assert any(r.startswith("STORED_STAGES_MODIFIED") for r in check_reproducibility(runner2, exp2.experiment_id, deep=False).reasons)


def test_code_version_difference_is_explicit(tmp_path):
    ctx = setup_lab(tmp_path)
    exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
    newer = ResearchRunner(ctx, trending_source(), "test-code-v2")
    shallow = check_reproducibility(newer, exp.experiment_id, deep=False)
    assert shallow.verdict == "NON_REPRODUCIBLE" and any(r.startswith("CODE_VERSION_DIFFERS") for r in shallow.reasons)
    deep = check_reproducibility(newer, exp.experiment_id, deep=True)  # re-executed under the new code: identical result
    assert deep.verdict == "REPRODUCIBLE" and any("code_version differs" in r for r in deep.reasons)


def test_unfinished_experiments_are_not_reproducible_yet(tmp_path):
    ctx = setup_lab(tmp_path)
    exp = ctx.experiments.preregister(supported_spec(), "x")
    rep = check_reproducibility(ResearchRunner(ctx, trending_source(), CODE_VERSION), exp.experiment_id)
    assert rep.verdict == "NON_REPRODUCIBLE" and rep.reasons[0].startswith("EXPERIMENT_NOT_FINISHED")


def test_integrity_hash_covers_every_input():
    s = supported_spec()
    base = integrity_hash(s, "d" * 64, "b" * 64)
    assert base == integrity_hash(supported_spec(), "d" * 64, "b" * 64)
    assert base != integrity_hash(s, "e" * 64, "b" * 64) and base != integrity_hash(s, "d" * 64, "c" * 64)
    for over in ({"random_seed": 99}, {"config_version": "cfg-2"}, {"code_version": "z"}):
        assert integrity_hash(supported_spec(**over), "d" * 64, "b" * 64) != base


# ------------------------------------------------------------------ worker + queue restart
def _worker(ctx, source=None):
    runner = ResearchRunner(ctx, source or trending_source(), CODE_VERSION)
    q = ResearchQueue(ctx.root / "research_queue.jsonl", ctx.clock)
    pb = ResearchPlaybook()
    pb.register(TriggerType.PERFORMANCE_DRIFT, lambda task: supported_spec())
    return ResearchWorker(runner, q, pb), q


def _drift_event(sev="HIGH", trig="PERFORMANCE_DRIFT", target="rolling_return"):
    return ResearchEvent("EVT-t", "PERFORMANCE_DRIFT", trig, sev, target, {}, "2024-01-02T00:00:00+00:00")


def test_worker_turns_a_queued_task_into_a_preregistered_experiment_and_runs_it(tmp_path):
    ctx = setup_lab(tmp_path)
    worker, q = _worker(ctx)
    task = q.enqueue(trigger_from_event(_drift_event()))
    res = worker.process_next()
    t = q.get(task.task_id)
    assert res.outcome.status == ExperimentStatus.COMPLETED and t.status == TaskStatus.COMPLETED and t.experiment_id == res.outcome.experiment_id
    exp = ctx.experiments.get(t.experiment_id)
    assert exp.created_by == "research_worker" and exp.status == ExperimentStatus.COMPLETED
    assert worker.process_next() is None  # queue drained


def test_tasks_without_a_human_approved_playbook_are_rejected_not_improvised(tmp_path):
    ctx = setup_lab(tmp_path)
    worker, q = _worker(ctx)
    task = q.enqueue(trigger_from_event(_drift_event(trig="COST_DRIFT", target="fees")))
    res = worker.process_next()
    assert res.outcome is None and q.get(task.task_id).status == TaskStatus.REJECTED and "playbook" in q.get(task.task_id).detail
    assert ctx.experiments.all() == []  # nothing was run or registered


def test_worker_restart_resumes_an_interrupted_task_with_the_same_experiment(tmp_path, monkeypatch):
    ctx = setup_lab(tmp_path)
    worker, q = _worker(ctx)
    task = q.enqueue(trigger_from_event(_drift_event()))
    monkeypatch.setattr(worker.runner, "_robustness", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        worker.process_next()
    interrupted = ResearchQueue(ctx.root / "research_queue.jsonl", ctx.clock).get(task.task_id)
    assert interrupted.status == TaskStatus.RUNNING and interrupted.experiment_id  # linked before the crash
    worker2, q2 = _worker(ctx)  # fresh process
    res = worker2.process_next()
    t = q2.get(task.task_id)
    assert res.outcome.experiment_id == interrupted.experiment_id and t.status == TaskStatus.COMPLETED and t.attempts == 2
    assert len(ctx.experiments.all()) == 1  # no duplicate experiment was created


def test_failed_experiment_marks_the_task_failed_with_the_reason(tmp_path):
    ctx = setup_lab(tmp_path)
    worker, q = _worker(ctx)
    worker.playbook.register(TriggerType.PERFORMANCE_DRIFT, lambda task: supported_spec(resources=ResourceLimits(max_runtime_seconds=0.0, max_candidate_count=10)))
    task = q.enqueue(trigger_from_event(_drift_event()))
    res = worker.process_next()
    assert res.outcome.status == ExperimentStatus.FAILED and q.get(task.task_id).status == TaskStatus.FAILED and "max_runtime" in q.get(task.task_id).last_error


def test_invalid_playbook_specs_reject_the_task_without_stopping_the_worker(tmp_path):
    ctx = setup_lab(tmp_path)
    worker, q = _worker(ctx)
    worker.playbook.register(TriggerType.PERFORMANCE_DRIFT, lambda task: make_spec(hypothesis=" "))
    task = q.enqueue(trigger_from_event(_drift_event()))
    worker.process_next()
    assert q.get(task.task_id).status == TaskStatus.REJECTED and "invalid specification" in q.get(task.task_id).detail


def test_worker_never_activates_or_approves_anything(tmp_path):
    ctx = setup_lab(tmp_path)
    from tests.lab_fixtures import bootstrap_v1
    bootstrap_v1(ctx)
    worker, q = _worker(ctx)
    q.enqueue(trigger_from_event(_drift_event()))
    worker.process_next()
    assert ctx.manifests.load_active("APEX-V1").model_version == "v1-model" and ctx.versions.active_version("APEX-V1").model_version == "v1-model"
    assert len(ctx.manifests.history("APEX-V1")) == 1
