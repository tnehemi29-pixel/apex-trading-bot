"""Research worker service, recovery, shadow scheduling, the promotion workflow, immutability and research-integrity invariants
(Phase 9 sections 8-10, 25-27, 31, 36 'Research')."""

import json

import pandas as pd
import pytest

from apex.ops import research_invariants as ri
from apex.ops.audit import AuditEventType as A
from apex.ops.health import ComponentStatus as CS
from apex.ops.research_ops import PromotionWorkflow, ShadowSchedule, ShadowScheduler, WorkerStatus
from apex.research_lab import promotion as pm
from apex.research_lab import run_store as rs
from apex.research_lab.common import ExperimentStatus, GovernanceError, IntegrityError, ModelState, TaskStatus
from apex.research_lab.drift import ResearchEvent
from apex.research_lab.spec import PeriodSpec
from apex.research_lab.triggers import trigger_from_event
from tests.lab_fixtures import UNIVERSE, supported_spec, trending_source
from tests.ops_lab import make_service, ops_with_baseline, run_supported, to_promotion_pending


def _event(sev="HIGH"):
    return ResearchEvent("EVT-1", "PERFORMANCE_DRIFT", "PERFORMANCE_DRIFT", sev, "rolling_return", {}, "2024-01-02T00:00:00+00:00")


def _crash_runner(runner, monkeypatch):
    monkeypatch.setattr(runner, "_robustness", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))


# ================================================================== worker service
def test_worker_lifecycle_start_pause_resume_shutdown_with_persisted_state(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, _ = make_service(ops)
    assert svc.status == WorkerStatus.STOPPED
    svc.start()
    st = json.loads((ops.ops_dir / "worker" / "research-worker-1.json").read_text())["state"]
    for f in ("worker_id", "startup_time", "last_heartbeat", "current_task", "current_stage", "last_completed_task", "error_state"):
        assert f in st
    assert st["status"] == "RUNNING" and st["startup_time"] and st["last_heartbeat"] and ops.health.status_of("research_worker") == CS.HEALTHY
    svc.pause("maintenance")
    assert svc.status == WorkerStatus.PAUSED and svc.step() is None  # a paused worker does not touch the queue
    svc.resume()
    svc.shutdown("done")
    assert svc.status == WorkerStatus.STOPPED and ops.health.status_of("research_worker") == CS.DISABLED
    with pytest.raises(GovernanceError):
        svc.pause()
    with pytest.raises(GovernanceError):
        svc.resume()
    kinds = [r["ids"]["kind"] for r in ops.audit.read(A.WORKER_EVENT)]
    assert kinds == ["START", "PAUSE", "RESUME", "SHUTDOWN"]


def test_worker_state_survives_a_restart(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, _, _ = make_service(ops)
    svc.start()
    svc.pause("x")
    again, _, _ = make_service(ops)
    assert again.status == WorkerStatus.PAUSED and again.state["startup_time"] == svc.state["startup_time"]
    with pytest.raises(GovernanceError, match="already"):
        again.start()  # a PAUSED worker is resumed, not restarted
    p = ops.ops_dir / "worker" / "research-worker-1.json"
    d = json.loads(p.read_text())
    d["state"]["status"] = "RUNNING"
    p.write_text(json.dumps(d))
    with pytest.raises(IntegrityError, match="hash check"):
        make_service(ops)


def test_worker_runs_a_queued_task_end_to_end_and_records_progress(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, _ = make_service(ops)
    svc.start()
    task = queue.enqueue(trigger_from_event(_event()))
    res = svc.step()
    assert res["experiment_id"] and queue.get(task.task_id).status == TaskStatus.COMPLETED and svc.state["last_completed_task"] == task.task_id
    assert svc.state["current_task"] is None and svc.state["current_stage"] is None
    ev = [r["event_type"] for r in ops.audit.read()]
    assert "EXPERIMENT_COMPLETED" in ev and "RESEARCH_TASK" in ev
    assert ops.gov.experiments.get(res["experiment_id"]).status == ExperimentStatus.COMPLETED
    assert svc.step() is None  # drained


def test_stage_progress_is_reported_through_heartbeats(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, runner = make_service(ops)
    svc.start()
    seen = []
    orig = svc._on_stage
    runner.on_stage = lambda e, s: (seen.append(s), orig(e, s))
    queue.enqueue(trigger_from_event(_event()))
    svc.step()
    assert seen[0] == "01_preregistration" and seen[-1] == "13_decision" and seen == sorted(seen)  # stages are reported in pipeline order
    assert svc.state["last_heartbeat"] and ops.health.component("research_worker").last_heartbeat


def test_worker_never_touches_the_paper_directory(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, _ = make_service(ops)
    svc.start()
    queue.enqueue(trigger_from_event(_event()))
    svc.step()
    assert not ops.paper_dir.exists()  # the research process wrote nothing under paper/


def test_a_worker_crash_marks_it_failed_and_it_can_be_restarted(tmp_path, monkeypatch):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, _ = make_service(ops)
    svc.start()
    queue.enqueue(trigger_from_event(_event()))
    monkeypatch.setattr(svc._worker, "process_next", lambda: (_ for _ in ()).throw(RuntimeError("queue file unreadable")))
    r = svc.step()
    assert "queue file unreadable" in r["error"] and svc.status == WorkerStatus.FAILED and ops.health.status_of("research_worker") == CS.FAILED
    assert "RESEARCH_WORKER_FAILURE" in [e["event_type"] for e in ops.health.events()]
    monkeypatch.undo()
    svc.start()
    assert svc.status == WorkerStatus.RUNNING and svc.state["error_state"] is None and svc.step()["experiment_id"]


def test_a_stale_running_worker_is_recognized_as_crashed_and_taken_over_without_a_flag(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, _ = make_service(ops)
    svc.start()
    ops.clock.t = pd.Timestamp(ops.clock()) + pd.Timedelta(hours=2)  # far past the worker's 1h heartbeat timeout
    svc2, _, _ = make_service(ops)
    svc2.start()
    assert svc2.status == WorkerStatus.RUNNING and "CRASH_DETECTED" in [r["ids"]["kind"] for r in ops.audit.read(A.WORKER_EVENT)]
    with pytest.raises(GovernanceError, match="live worker"):
        svc2.start()  # this instance owns it now


def test_heartbeat_timeout_makes_the_worker_stale(tmp_path):
    ops, _ = ops_with_baseline(tmp_path, )
    svc, _, _ = make_service(ops)
    svc.start()
    later = pd.Timestamp(ops.clock()) + pd.Timedelta(hours=5)
    assert "research_worker" in ops.health.check_heartbeats(later) and ops.health.status_of("research_worker") == CS.STALE
    svc.step()  # the next heartbeat brings it back
    assert ops.health.status_of("research_worker") == CS.HEALTHY


# ================================================================== queue recovery
def test_restart_resumes_an_interrupted_task_from_verified_checkpoints_without_duplicating(tmp_path, monkeypatch):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, runner = make_service(ops)
    svc.start()
    task = queue.enqueue(trigger_from_event(_event()))
    _crash_runner(runner, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        svc.step()  # the process dies mid-experiment
    monkeypatch.undo()
    interrupted = queue.get(task.task_id)
    assert interrupted.status == TaskStatus.RUNNING and interrupted.experiment_id
    svc2, queue2, runner2 = make_service(ops)  # restart in a new process
    with pytest.raises(GovernanceError, match="live worker"):
        svc2.start()  # the crashed worker's heartbeat is still fresh: it may be alive, so a second one is refused
    decisions = svc2.start(takeover=True)
    assert [(d.task_id, d.decision) for d in decisions] == [(task.task_id, "RESUME")]
    assert decisions[0].valid_stages and not decisions[0].invalid_stages and "verified checkpoint" in decisions[0].detail
    res = svc2.step()
    assert res["experiment_id"] == interrupted.experiment_id and queue2.get(task.task_id).status == TaskStatus.COMPLETED
    assert len(ops.gov.experiments.all()) == 1  # no duplicate experiment
    rec = [json.loads(l) for l in (ops.ops_dir / "worker" / "research-worker-1_events.jsonl").read_text().splitlines()]
    assert any(r["kind"] == "RECOVERY" and r["decision"] == "RESUME" for r in rec)


def test_a_completed_experiment_is_never_run_again_after_a_restart(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, runner = make_service(ops)
    svc.start()
    task = queue.enqueue(trigger_from_event(_event()))
    svc.step()
    done_id = queue.get(task.task_id).experiment_id
    queue._store.append({"event": "REQUEUED", "task_id": task.task_id, "detail": "simulated stale RUNNING", "at": "x"})
    queue._store.append({"event": "CLAIMED", "task_id": task.task_id, "at": "x"})  # a crash left the finished task looking RUNNING
    svc.shutdown("clean stop")  # the finished worker stops; the queue is then damaged as if a crash interrupted the completion record
    svc2, queue2, runner2 = make_service(ops)
    runner2.run = lambda *a, **k: pytest.fail("a completed experiment must not run again")
    d = svc2.start()
    assert [x.decision for x in d] == ["ALREADY_COMPLETE"] and queue2.get(task.task_id).status == TaskStatus.COMPLETED and queue2.get(task.task_id).experiment_id == done_id


def test_an_ambiguous_checkpoint_fails_clearly_and_is_never_silently_recomputed(tmp_path, monkeypatch):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, runner = make_service(ops)
    svc.start()
    task = queue.enqueue(trigger_from_event(_event()))
    _crash_runner(runner, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        svc.step()
    monkeypatch.undo()
    exp_id = queue.get(task.task_id).experiment_id
    store = rs.ExperimentRunStore(ops.gov.runs_dir, exp_id)
    (store.dir / f"{rs.STAGE_BASELINE}.json").write_text('{"stage": "x", "output": {"tampered": 1}, "output_hash": "beef"}')
    (store.dir / f"{rs.STAGE_LEAKAGE}.json").write_text("{malformed")
    svc2, queue2, runner2 = make_service(ops)
    runner2.run = lambda *a, **k: pytest.fail("must not restart from an ambiguous state")
    d = svc2.start(takeover=True)
    assert d[0].decision == "FAIL_AMBIGUOUS_CHECKPOINT" and set(d[0].invalid_stages) == {rs.STAGE_BASELINE, rs.STAGE_LEAKAGE} and "refusing to guess" in d[0].detail
    t = queue2.get(task.task_id)
    assert t.status == TaskStatus.FAILED and "AMBIGUOUS_CHECKPOINT" in t.last_error
    assert svc2.step() is None  # nothing is re-run behind the operator's back


def test_operator_reset_quarantines_invalid_checkpoints_and_requeues(tmp_path, monkeypatch):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, runner = make_service(ops)
    svc.start()
    task = queue.enqueue(trigger_from_event(_event()))
    _crash_runner(runner, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        svc.step()
    monkeypatch.undo()
    exp_id = queue.get(task.task_id).experiment_id
    store = rs.ExperimentRunStore(ops.gov.runs_dir, exp_id)
    (store.dir / f"{rs.STAGE_BASELINE}.json").write_text("{malformed")
    svc2, queue2, _ = make_service(ops)
    svc2.start(takeover=True)
    quarantined = svc2.operator_reset_task(task.task_id, "nehemiah", "inspected the corrupt file")
    assert quarantined == [rs.STAGE_BASELINE] and (store.dir / f"{rs.STAGE_BASELINE}.json.quarantined").exists()  # kept for inspection, never deleted
    assert queue2.get(task.task_id).status == TaskStatus.QUEUED
    assert svc2.step()["experiment_id"] == exp_id and ops.gov.experiments.get(exp_id).status == ExperimentStatus.COMPLETED
    assert any(r["ids"]["kind"] == "OPERATOR_RESET" for r in ops.audit.read(A.WORKER_EVENT))


def test_queue_with_no_interrupted_tasks_recovers_nothing(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    svc, queue, _ = make_service(ops)
    queue.enqueue(trigger_from_event(_event()))
    assert svc.start() == [] and queue.all()[0].status == TaskStatus.QUEUED


# ================================================================== immutability of research results
def test_run_store_results_are_immutable_but_idempotent(tmp_path):
    store = rs.ExperimentRunStore(tmp_path, "EXP-1")
    h = store.write_stage("05_x", {"a": 1})
    assert store.write_stage("05_x", {"a": 1}) == h  # identical: no-op
    with pytest.raises(IntegrityError, match="immutable"):
        store.write_stage("05_x", {"a": 2})
    assert store.read_stage("05_x") == {"a": 1}
    store.write_text("report.md", "hello")
    store.write_text("report.md", "hello")
    with pytest.raises(IntegrityError, match="immutable"):
        store.write_text("report.md", "changed")
    (store.dir / "05_x.json").write_text("{corrupt")  # an unreadable file may be replaced (recomputation), a readable one may not
    store.write_stage("05_x", {"a": 1})


def test_failure_and_reproducibility_records_are_versioned_never_overwritten(tmp_path):
    store = rs.ExperimentRunStore(tmp_path, "EXP-1")
    store.write_stage("failure", {"message": "first"})
    store.write_stage("failure", {"message": "second"})
    store.write_stage("failure", {"message": "third"})
    assert store.read_stage("failure") == {"message": "third"}
    assert [json.loads((store.dir / f"failure.v{n}.json").read_text())["output"]["message"] for n in (1, 2)] == ["first", "second"]
    store.write_stage(rs.STAGE_REPRODUCIBILITY, {"verdict": "NON_REPRODUCIBLE"})
    store.write_stage(rs.STAGE_REPRODUCIBILITY, {"verdict": "REPRODUCIBLE"})
    assert (store.dir / f"{rs.STAGE_REPRODUCIBILITY}.v1.json").exists()


def test_a_completed_experiment_cannot_be_rerun_into_new_results(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, out = run_supported(ops)
    again = runner.run(exp.experiment_id)
    assert again.result_hash == out.result_hash
    store = rs.ExperimentRunStore(ops.gov.runs_dir, exp.experiment_id)
    with pytest.raises(IntegrityError):
        store.write_stage(rs.STAGE_DECISION, {"decision": "SUPPORTED", "reason": "rewritten"})


def test_activation_records_and_shadow_results_are_append_only(tmp_path):
    ops, reg = ops_with_baseline(tmp_path)
    p = ops.gov.root / "activations.jsonl"
    before = p.read_text()
    ops.gov.artifacts.save_config({"x": 1})
    assert p.read_text() == before and ops.gov.manifests.verify_chain()
    h = ops.gov.artifacts.save_config({"x": 1})
    assert ops.gov.artifacts.save_config({"x": 1}) == h  # content addressed: the same content is the same artifact, a different content a different one
    assert ops.gov.artifacts.save_config({"x": 2}) != h


# ================================================================== shadow scheduling
def _shadow_ready(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    source = trending_source()
    exp, runner, out = run_supported(ops, source)
    PromotionWorkflow(ops).register_shadow(exp.spec.candidate_model_version, "nehemiah")
    return ops, exp, source


def test_only_shadow_models_can_be_scheduled_and_cadences_are_validated(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, out = run_supported(ops)
    sch = ShadowScheduler(ops)
    v = exp.spec.candidate_model_version
    with pytest.raises(GovernanceError, match="not in SHADOW"):
        sch.register(ShadowSchedule(v, exp.experiment_id, "daily"))
    PromotionWorkflow(ops).register_shadow(v, "nehemiah")
    with pytest.raises(GovernanceError, match="cadence"):
        sch.register(ShadowSchedule(v, exp.experiment_id, "hourly"))
    sch.register(ShadowSchedule(v, exp.experiment_id, "daily"))
    assert [s.cadence for s in sch.schedules()] == ["daily"]


def test_shadow_cadences_decide_when_a_session_is_due(tmp_path):
    ops, exp, source = _shadow_ready(tmp_path)
    sch = ShadowScheduler(ops)
    v = exp.spec.candidate_model_version
    now = pd.Timestamp(ops.clock())
    sch.register(ShadowSchedule(v, exp.experiment_id, "daily", bars_per_session=3))
    assert [s.model_version for s in sch.due(now)] == [v]  # never run yet
    sch.run(sch.schedules()[0], source)
    assert sch.due(now + pd.Timedelta(hours=1)) == [] and len(sch.due(now + pd.Timedelta(days=1, minutes=1))) == 1
    sch.register(ShadowSchedule(v, exp.experiment_id, "weekly"))
    assert sch.due(now + pd.Timedelta(days=2)) == [] and len(sch.due(now + pd.Timedelta(days=8))) == 1
    sch.register(ShadowSchedule(v, exp.experiment_id, "after_experiment"))
    assert sch.due(now + pd.Timedelta(hours=1)) == [] and len(sch.due(now, {"experiment_completed"})) == 1 and sch.due(now, {"drift_trigger"}) == []
    sch.register(ShadowSchedule(v, exp.experiment_id, "after_drift"))
    assert len(sch.due(now, {"drift_trigger"})) == 1


def test_a_shadow_session_persists_separately_and_never_touches_the_paper_side(tmp_path):
    ops, exp, source = _shadow_ready(tmp_path)
    sch = ShadowScheduler(ops)
    v = exp.spec.candidate_model_version
    sch.register(ShadowSchedule(v, exp.experiment_id, "daily", bars_per_session=3))
    rec = sch.run(sch.schedules()[0], source, trigger="schedule")
    assert rec["status"] == "COMPLETED" and rec["observations"] == 3 * len(UNIVERSE) and rec["portfolio_type"] == "SHADOW"
    assert sch.sessions(v)[0]["session_id"] == rec["session_id"] and (ops.ops_dir / "shadow_sessions" / "sessions.jsonl").exists()
    recs = ops.gov.shadow.load_records(v)
    assert len(recs) == 6 and {r["portfolio_type"] for r in recs} == {"SHADOW"} and all(r["hypothetical_trade"]["orders_placed"] == 0 for r in recs)
    assert not ops.paper_dir.exists() and ops.audit.read(A.SHADOW_UPDATE)


def test_a_failing_shadow_session_is_recorded_not_raised(tmp_path):
    ops, exp, source = _shadow_ready(tmp_path)
    sch = ShadowScheduler(ops)
    v = exp.spec.candidate_model_version
    sch.register(ShadowSchedule(v, exp.experiment_id, "daily"))

    class Broken:
        def get_ohlcv(self, *a, **k):
            raise ConnectionError("provider down")
    rec = sch.run(sch.schedules()[0], Broken())
    assert rec["status"] == "FAILED" and "provider down" in rec["error"] and ops.gov.shadow.observation_count(v) == 0
    assert sch.due(pd.Timestamp(ops.clock()) + pd.Timedelta(hours=1))  # a FAILED session does not count as the last successful run


# ================================================================== promotion workflow
def test_shadow_report_is_labeled_shadow_and_shows_progress(tmp_path):
    ops, exp, source = _shadow_ready(tmp_path)
    ShadowScheduler(ops)
    wf = PromotionWorkflow(ops)
    rep = wf.shadow_report(exp.spec.candidate_model_version)
    assert rep["reporting_category"] == "SHADOW" and rep["portfolio_type"] == "SHADOW" and rep["state"] == "SHADOW" and rep["observations"] == 0
    assert rep["required_observations"] == exp.spec.promotion.min_shadow_observations and "not portfolio performance" in rep["note"]


def test_the_full_promotion_workflow_needs_an_explicit_human_approval(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, wf = to_promotion_pending(ops)
    cand = exp.spec.candidate_model_version
    v1 = ops.gov.manifests.load_active("APEX-V1")
    assert ops.gov.versions.get(cand).state == ModelState.PROMOTION_PENDING and "named human" in wf.next_action(cand)
    assert ops.gov.manifests.load_active("APEX-V1") == v1  # the gate passing changed nothing: NO promotion by metric
    with pytest.raises(pm.ActivationRejected, match="human"):
        wf.approve(cand, "research_runner", "auto", "cfg-1", "APEX-V2")
    ev = wf.approve(cand, "nehemiah", "criteria met and shadow period clean", "cfg-1", "APEX-V2")
    m = ops.gov.manifests.load_active("APEX-V1")
    assert m.model_version == cand and m.strategy_version == "APEX-V2" and ev.approver_name == "nehemiah" and ev.previous_active_hash == v1.manifest_hash()
    from apex.ops.manifest_check import verify_active_manifest
    assert verify_active_manifest(ops, "APEX-V1").ok  # the NEW manifest passes the same end-to-end verification the paper engine applies
    audit = ops.audit.read(A.PROMOTION_APPROVAL)
    assert audit[0]["detail"]["post_activation_verification_ok"] is True and audit[0]["detail"]["approver"] == "nehemiah" and ops.audit.read(A.PROMOTION_REQUEST)


def test_approval_needs_a_registered_configuration_version(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, wf = to_promotion_pending(ops)
    with pytest.raises(pm.ActivationRejected, match="configuration registry"):
        wf.approve(exp.spec.candidate_model_version, "nehemiah", "ok", "cfg-UNREGISTERED", "APEX-V2")
    assert ops.gov.versions.get(exp.spec.candidate_model_version).state == ModelState.PROMOTION_PENDING


def test_rollback_through_the_workflow_is_audited(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, wf = to_promotion_pending(ops)
    wf.approve(exp.spec.candidate_model_version, "nehemiah", "ok", "cfg-1", "APEX-V2")
    ev = wf.rollback("APEX-V1", "apex-v1-ensemble", "nehemiah", "verification of the rollback path", "CFG-V1-BASELINE")
    assert ev.kind == "ROLLBACK" and ops.gov.manifests.load_active("APEX-V1").model_version == "apex-v1-ensemble" and ops.audit.read(A.ROLLBACK)
    from apex.ops.manifest_check import verify_active_manifest
    assert verify_active_manifest(ops, "APEX-V1").ok


def test_next_action_is_descriptive_only(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, out = run_supported(ops)
    wf = PromotionWorkflow(ops)
    before = ops.gov.versions.get(exp.spec.candidate_model_version).state
    assert "shadow" in wf.next_action(exp.spec.candidate_model_version).lower() and ops.gov.versions.get(exp.spec.candidate_model_version).state == before


# ================================================================== research-integrity invariants
def test_a_clean_lab_has_no_research_integrity_violations(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, wf = to_promotion_pending(ops)
    wf.approve(exp.spec.candidate_model_version, "nehemiah", "ok", "cfg-1", "APEX-V2")
    assert ri.check_research_integrity(ops) == []


def test_preregistration_tampering_is_detected(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, out = run_supported(ops)
    p = ops.gov.root / "experiments.jsonl"
    lines = p.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["spec"]["hypothesis"] = "rewritten"
    p.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    assert "PREREGISTRATION_TAMPERED" in {v.code for v in ri.check_research_integrity(ops)}


def test_historical_results_cannot_be_overwritten_and_tampering_is_detected(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, out = run_supported(ops)
    store = rs.ExperimentRunStore(ops.gov.runs_dir, exp.experiment_id)
    with pytest.raises(IntegrityError):
        store.write_stage(rs.STAGE_OOS, {"tampered": True})
    (store.dir / f"{rs.STAGE_OOS}.json").write_text(json.dumps({"stage": rs.STAGE_OOS, "output": {"tampered": True}, "output_hash": __import__("apex.research_lab.common", fromlist=["hash_of"]).hash_of({"tampered": True})}))
    assert "RESULT_OVERWRITTEN" in {v.code for v in ri.check_research_integrity(ops)}
    (store.dir / "report.md").write_text("edited")
    assert "REPORT_OVERWRITTEN" in {v.code for v in ri.check_research_integrity(ops)}


def test_oos_locked_data_cannot_enter_training(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    ops.gov.oos_locks.lock(PeriodSpec("2022-01-01", "2022-12-31"), UNIVERSE, "nehemiah", "final OOS")  # placed BEFORE the experiment runs
    exp = ops.gov.experiments  # registration itself refuses an experiment that fits on the locked window
    from apex.research_lab.common import OOSLockedError
    with pytest.raises(OOSLockedError):
        exp.preregister(supported_spec(), "tester")
    # a violation that slipped in (lock placed first, spec forced in through the store) is caught by the invariant scan
    ops2, _ = ops_with_baseline(tmp_path / "two")
    e = ops2.gov.experiments.preregister(supported_spec(), "tester")
    ops2.gov.experiments.set_status(e.experiment_id, ExperimentStatus.RUNNING)
    ops2.gov.oos_locks._store.append({"event": "LOCKED", "lock_id": "OOS-x", "start": "2021-07-01", "end": "2021-12-31", "universe": list(UNIVERSE), "locked_by": "n",
                                       "reason": "r", "at": "2000-01-01T00:00:00+00:00", "OOS_LOCKED": True})
    assert "OOS_IN_TRAINING" in {v.code for v in ri.check_research_integrity(ops2)}


def test_the_active_model_cannot_be_mutated_in_place(tmp_path):
    ops, reg = ops_with_baseline(tmp_path)
    assert ri.check_research_integrity(ops) == []
    p = ops.gov.artifacts.path_for(reg.artifact_hash)
    p.write_text(p.read_text().replace("APEX-V1", "APEX-VX", 1))
    assert "ACTIVE_MODEL_MUTATED" in {v.code for v in ri.check_research_integrity(ops)}


def test_a_rejected_model_cannot_become_active(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    exp, runner, out = run_supported(ops)
    gov = ops.gov
    cand = exp.spec.candidate_model_version
    gov.versions.transition(cand, ModelState.SHADOW, "n", "x")
    gov.versions.transition(cand, ModelState.REJECTED, "n", "rejected after shadow review")
    with pytest.raises(GovernanceError):
        gov.versions.transition(cand, ModelState.PROMOTION_PENDING, "n", "try")
    with pytest.raises(pm.ActivationRejected):
        pm.approve(gov, cand, "nehemiah", "force it", "cfg-1", "APEX-V2", exp.experiment_id)
    # if a rejected version somehow appeared in an activation, the invariant scan reports it
    from apex.research_lab.manifest import ActiveModelManifest
    m = gov.manifests.load_active("APEX-V1")
    bad = ActiveModelManifest(**{**m.__dict__, "model_version": cand, "artifact_hash": gov.versions.get(cand).artifact_hash})
    gov.manifests.append_activation("PROMOTION", bad, m.model_version, {"approver": "x", "approval_reason": "y"}, "ACT-BAD")
    assert "REJECTED_MODEL_ACTIVE" in {v.code for v in ri.check_research_integrity(ops)}


def test_shadow_operations_do_not_change_the_paper_engine_state(tmp_path):
    from tests.ops_fixtures import drive, new_runtime, scenario
    ops, _ = ops_with_baseline(tmp_path)
    rt = new_runtime(ops)
    rt.start()
    drive(rt, scenario(1)[:3])
    before = ri.state_fingerprint(rt.engine)
    source = trending_source()
    exp, runner, out = run_supported(ops, source)
    wf = PromotionWorkflow(ops)
    wf.register_shadow(exp.spec.candidate_model_version, "nehemiah")
    sch = ShadowScheduler(ops)
    sch.register(ShadowSchedule(exp.spec.candidate_model_version, exp.experiment_id, "daily", bars_per_session=3))
    sch.run(sch.schedules()[0], source)
    assert ri.state_fingerprint(rt.engine) == before and ri.check_research_integrity(ops) == []


def test_shadow_record_with_a_wrong_type_is_flagged(tmp_path):
    ops, _ = ops_with_baseline(tmp_path)
    ops.gov.shadow.records.append({"shadow_model_version": "m", "portfolio_type": "ACTIVE_PAPER", "timestamp": "t", "asset": "A"})
    assert "SHADOW_RECORD_TYPE" in {v.code for v in ri.check_research_integrity(ops)}

