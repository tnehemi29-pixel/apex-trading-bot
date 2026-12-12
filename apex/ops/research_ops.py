"""Operational research layer (Phase 9, sections 8-10, 25-26): an independently runnable, restart-safe research worker
service; shadow scheduling; and the shadow-to-promotion workflow.

Isolation: this layer writes ONLY under `<root>/lab/` and `<root>/ops/`. It never opens, imports or mutates the paper engine,
the paper session store or the paper stores (asserted by tests). Nothing here approves, activates or rolls back a model
automatically: `PromotionWorkflow.approve` is the single human-facing entry and needs a named approver.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.manifest_check import verify_active_manifest
from apex.regime.labeling import threshold_regime
from apex.research_lab import promotion as pm
from apex.research_lab import run_store as rs
from apex.research_lab.common import ExperimentStatus, GovernanceError, IntegrityError, JsonlStore, ModelState, TaskStatus, canonical_json, hash_of, to_plain
from apex.research_lab.features import build_feature_matrix
from apex.research_lab.runner import ResearchRunner
from apex.research_lab.shadow import ShadowRunner, shadow_performance
from apex.research_lab.triggers import ResearchPlaybook, ResearchQueue
from apex.research_lab.worker import ResearchWorker


# ====================================================================== worker service
class WorkerStatus(str, Enum):
    STOPPED = "STOPPED"
    RECOVERING = "RECOVERING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    FAILED = "FAILED"


@dataclass
class RecoveryDecision:
    task_id: str
    experiment_id: str | None
    decision: str  # RESUME | ALREADY_COMPLETE | FAIL_AMBIGUOUS_CHECKPOINT | REQUEUE_NEW
    valid_stages: list[str] = field(default_factory=list)
    invalid_stages: list[str] = field(default_factory=list)
    detail: str = ""


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class ResearchWorkerService:
    """start / pause / resume / recover / shutdown, with persisted worker state and heartbeats. It runs in its OWN process."""

    def __init__(self, ops: OpsContext, runner: ResearchRunner, queue: ResearchQueue, playbook: ResearchPlaybook, worker_id: str = "research-worker-1",
                 max_attempts: int = 3) -> None:
        self.ops, self.runner, self.queue, self.playbook, self.worker_id, self.max_attempts = ops, runner, queue, playbook, worker_id, max_attempts
        self._worker = ResearchWorker(runner, queue, playbook, max_attempts)
        self._path = ops.ops_dir / "worker" / f"{worker_id}.json"
        self._events = JsonlStore(ops.ops_dir / "worker" / f"{worker_id}_events.jsonl")
        self.state: dict[str, Any] = {"worker_id": worker_id, "status": WorkerStatus.STOPPED.value, "startup_time": None, "last_heartbeat": None, "current_task": None,
                                      "current_stage": None, "last_completed_task": None, "error_state": None, "progress": None}
        from apex.ops import options_research  # noqa: PLC0415 -- explicit UNAVAILABLE handler: OPTIONS_RESEARCH never falls through to the ETF pipeline
        options_research.install(runner)
        self._owned = False  # True once THIS instance started the worker (a second start() on it is a plain error)
        self._load()
        runner.on_stage = self._on_stage

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        if self._path.exists():
            d = json.loads(self._path.read_text())
            if hash_of(d["state"]) != d["hash"]:
                raise IntegrityError(f"worker state {self._path.name} failed its hash check")
            self.state = d["state"]

    def _save(self) -> None:
        _atomic(self._path, canonical_json({"state": self.state, "hash": hash_of(self.state)}))

    def _event(self, kind: str, **detail: Any) -> None:
        self._events.append({"at": pd.Timestamp(self.ops.clock()).isoformat(), "kind": kind, **to_plain(detail)})
        self.ops.audit.record(AuditEventType.WORKER_EVENT, "research_worker", SYSTEM_VERSION, {"worker_id": self.worker_id, "kind": kind}, to_plain(detail))

    def _heartbeat(self) -> None:
        self.state["last_heartbeat"] = pd.Timestamp(self.ops.clock()).isoformat()
        self.ops.health.heartbeat("research_worker")
        self._save()

    def _on_stage(self, experiment_id: str, stage: str) -> None:
        self.state["current_stage"], self.state["progress"] = stage, f"{experiment_id}:{stage}"
        self._heartbeat()

    # ------------------------------------------------------------------ lifecycle
    @property
    def status(self) -> WorkerStatus:
        return WorkerStatus(self.state["status"])

    def _heartbeat_age(self) -> float | None:
        hb = self.state.get("last_heartbeat")
        return None if not hb else (pd.Timestamp(self.ops.clock()) - pd.Timestamp(hb)).total_seconds()

    def start(self, takeover: bool = False) -> list[RecoveryDecision]:
        """STOPPED/FAILED -> RECOVERING -> RUNNING. Recovery inspects interrupted tasks before anything new runs.

        A persisted RUNNING state found by a NEW process is crash residue only if its heartbeat is stale (older than the worker's timeout) --
        otherwise another worker may be alive and starting is refused. `takeover=True` is the operator's assertion that the old process is dead.
        A deliberately PAUSED worker is resumed, never restarted."""
        if self.status == WorkerStatus.PAUSED:
            raise GovernanceError(f"worker {self.worker_id} is already PAUSED; resume() it")
        if self.status == WorkerStatus.RUNNING:
            timeout = self.ops.health.timeout_of("research_worker")
            age = self._heartbeat_age()
            if self._owned or not (takeover or age is None or (timeout is not None and age > timeout)):
                raise GovernanceError(f"worker {self.worker_id} is already RUNNING (last heartbeat {age if age is None else round(age)}s ago); "
                                      "a live worker is never started twice. Use takeover=True only after confirming the old process is dead")
            self._event("CRASH_DETECTED", last_heartbeat=self.state.get("last_heartbeat"), current_task=self.state.get("current_task"), takeover=takeover)
        self.state.update(status=WorkerStatus.RECOVERING.value, startup_time=pd.Timestamp(self.ops.clock()).isoformat(), error_state=None)
        self._save()
        decisions = self.recover()
        self.state["status"] = WorkerStatus.RUNNING.value
        self.ops.health.report_success("research_worker")
        self.ops.health.report_success("research_queue")
        self._owned = True
        self._event("START", recovered=len(decisions))
        self._heartbeat()
        return decisions

    def pause(self, reason: str = "") -> None:
        if self.status != WorkerStatus.RUNNING:
            raise GovernanceError("only a RUNNING worker can be paused")
        self.state["status"] = WorkerStatus.PAUSED.value
        self._event("PAUSE", reason=reason)
        self._save()

    def resume(self) -> None:
        if self.status != WorkerStatus.PAUSED:
            raise GovernanceError("only a PAUSED worker can be resumed")
        self.state["status"] = WorkerStatus.RUNNING.value
        self._event("RESUME")
        self._heartbeat()

    def shutdown(self, reason: str = "") -> None:
        """Clean stop: refuses while a task is mid-flight is unnecessary here (steps are synchronous), but a leftover current_task is recorded."""
        self.state.update(status=WorkerStatus.STOPPED.value, current_stage=None)
        self._event("SHUTDOWN", reason=reason)
        self.ops.health.disable("research_worker", "worker shut down")
        self._save()

    # ------------------------------------------------------------------ recovery
    def _inspect_checkpoints(self, experiment_id: str) -> tuple[list[str], list[str]]:
        store = rs.ExperimentRunStore(self.ops.gov.runs_dir, experiment_id)
        valid: list[str] = []
        invalid: list[str] = []
        if store.dir.exists():
            for p in sorted(store.dir.glob("*.json")):
                stage = p.stem
                if ".v" in stage:  # versioned history copies of failure / reproducibility records
                    continue
                (valid if store.try_read(stage) is not None else invalid).append(stage)
        return valid, invalid

    def recover(self) -> list[RecoveryDecision]:
        """Load queued tasks; identify interrupted ones; validate their checkpoints; resume ONLY from valid checkpoints; never duplicate a
        completed experiment; fail clearly on an ambiguous (corrupt) checkpoint; record every decision."""
        decisions: list[RecoveryDecision] = []
        reg = self.ops.gov.experiments
        interrupted = [t for t in self.queue.all() if t.status == TaskStatus.RUNNING]
        for t in interrupted:
            valid, invalid = self._inspect_checkpoints(t.experiment_id) if t.experiment_id else ([], [])
            exp_status = reg.get(t.experiment_id).status if t.experiment_id and reg.exists(t.experiment_id) else None
            if exp_status in (ExperimentStatus.COMPLETED, ExperimentStatus.INVALID):
                d = RecoveryDecision(t.task_id, t.experiment_id, "ALREADY_COMPLETE", valid, invalid, f"experiment already {exp_status.value}; not run again")
                self.queue.complete(t.task_id, "recovered: experiment had already finished")
            elif invalid:
                d = RecoveryDecision(t.task_id, t.experiment_id, "FAIL_AMBIGUOUS_CHECKPOINT", valid, invalid,
                                     f"checkpoint(s) {invalid} exist but fail integrity validation; refusing to guess. Use operator_reset_task after inspecting them.")
                self.queue.fail(t.task_id, "AMBIGUOUS_CHECKPOINT: " + ",".join(invalid))
            else:
                d = RecoveryDecision(t.task_id, t.experiment_id, "RESUME" if valid else "REQUEUE_NEW", valid, invalid,
                                     f"resuming from {len(valid)} verified checkpoint(s)" if valid else "no checkpoints; task will start cleanly")
                self.queue.recover_interrupted(self.max_attempts)
            decisions.append(d)
            self._event("RECOVERY", **to_plain(d.__dict__))
        return decisions

    def operator_reset_task(self, task_id: str, actor: str, reason: str) -> list[str]:
        """Explicit operator action for an AMBIGUOUS task: quarantine the invalid checkpoint files (renamed, never deleted) and re-queue."""
        t = self.queue.get(task_id)
        if not t.experiment_id:
            raise GovernanceError("task has no experiment to reset")
        _, invalid = self._inspect_checkpoints(t.experiment_id)
        store = rs.ExperimentRunStore(self.ops.gov.runs_dir, t.experiment_id)
        for stage in invalid:
            p = store.dir / f"{stage}.json"
            p.rename(store.dir / f"{stage}.json.quarantined")
        if t.status == TaskStatus.FAILED:
            self.queue._store.append({"event": "REQUEUED", "task_id": task_id, "detail": f"operator reset by {actor}: {reason}", "at": pd.Timestamp(self.ops.clock()).isoformat()})
        self._event("OPERATOR_RESET", task_id=task_id, actor=actor, reason=reason, quarantined=invalid)
        return invalid

    # ------------------------------------------------------------------ work
    def step(self) -> dict | None:
        """Process at most one queued task. PAUSED/STOPPED workers do nothing. Never raises for task failures (they are recorded)."""
        if self.status != WorkerStatus.RUNNING:
            return None
        self._heartbeat()
        try:
            res = self._worker.process_next()
        except Exception as exc:
            self.state.update(status=WorkerStatus.FAILED.value, error_state=f"{type(exc).__name__}: {exc}"[:300])
            self.ops.health.report_error("research_worker", self.state["error_state"])
            self._event("FAILURE", error=self.state["error_state"])
            self._save()
            return {"error": self.state["error_state"]}
        if res is None:
            self.state.update(current_task=None, current_stage=None)
            self._save()
            return None
        self.state.update(current_task=None, current_stage=None, last_completed_task=res.task_id)
        oc = res.outcome
        if oc is not None:
            ev = AuditEventType.EXPERIMENT_COMPLETED if oc.status == ExperimentStatus.COMPLETED else AuditEventType.EXPERIMENT_FAILED
            self.ops.audit.record(ev, "research_worker", SYSTEM_VERSION, {"task_id": res.task_id, "experiment_id": oc.experiment_id}, {"status": oc.status.value,
                                  "decision": oc.decision.value if oc.decision else None, "result_hash": oc.result_hash})
        self.ops.audit.record(AuditEventType.RESEARCH_TASK, "research_queue", SYSTEM_VERSION, {"task_id": res.task_id}, res.note)
        self._heartbeat()
        return {"task_id": res.task_id, "note": res.note, "experiment_id": oc.experiment_id if oc else None}


# ====================================================================== shadow scheduling
CADENCES = ("daily", "weekly", "after_experiment", "after_drift")


@dataclass(frozen=True)
class ShadowSchedule:
    model_version: str
    experiment_id: str
    cadence: str
    bars_per_session: int = 5
    registered_by: str = ""


class ShadowScheduler:
    """Configured shadow schedules and separately persisted shadow SESSIONS. A shadow session reads research data and writes only to
    `<lab>/shadow/` and `<ops>/shadow_sessions/`; it never opens the paper directory."""

    def __init__(self, ops: OpsContext) -> None:
        self.ops = ops
        self._sched = JsonlStore(ops.ops_dir / "shadow_sessions" / "schedules.jsonl")
        self._sessions = JsonlStore(ops.ops_dir / "shadow_sessions" / "sessions.jsonl")

    def register(self, schedule: ShadowSchedule) -> None:
        if schedule.cadence not in CADENCES:
            raise GovernanceError(f"cadence must be one of {CADENCES}")
        if self.ops.gov.versions.get(schedule.model_version).state != ModelState.SHADOW:
            raise GovernanceError(f"{schedule.model_version} is not in SHADOW state; only SHADOW models are scheduled")
        self._sched.append({"kind": "REGISTER", **to_plain(schedule), "at": pd.Timestamp(self.ops.clock()).isoformat()})

    def schedules(self) -> list[ShadowSchedule]:
        latest: dict[str, ShadowSchedule] = {}
        for r in self._sched.read_all():
            latest[r["model_version"]] = ShadowSchedule(r["model_version"], r["experiment_id"], r["cadence"], r["bars_per_session"], r["registered_by"])
        return list(latest.values())

    def sessions(self, model_version: str | None = None) -> list[dict]:
        return [r for r in self._sessions.read_all() if model_version is None or r["model_version"] == model_version]

    def due(self, now: pd.Timestamp, events: set[str] | None = None) -> list[ShadowSchedule]:
        """`events` may contain 'experiment_completed' / 'drift_trigger' to fire the event-driven cadences."""
        events = events or set()
        out = []
        for s in self.schedules():
            last = [r for r in self.sessions(s.model_version) if r["status"] == "COMPLETED"]
            last_at = pd.Timestamp(last[-1]["started_at"]) if last else None
            gap = None if last_at is None else (pd.Timestamp(now) - last_at)
            if s.cadence == "daily" and (gap is None or gap >= pd.Timedelta(days=1)):
                out.append(s)
            elif s.cadence == "weekly" and (gap is None or gap >= pd.Timedelta(days=7)):
                out.append(s)
            elif s.cadence == "after_experiment" and "experiment_completed" in events:
                out.append(s)
            elif s.cadence == "after_drift" and "drift_trigger" in events:
                out.append(s)
        return out

    def run(self, schedule: ShadowSchedule, source, trigger: str = "schedule") -> dict:
        """Feed the last `bars_per_session` bars of the SAME research data an active strategy would see through the shadow model."""
        gov = self.ops.gov
        exp = gov.experiments.get(schedule.experiment_id)
        spec = exp.spec
        started = pd.Timestamp(self.ops.clock()).isoformat()
        sid = "SHD-" + hash_of([schedule.model_version, started])[:10]
        record = {"session_id": sid, "model_version": schedule.model_version, "experiment_id": schedule.experiment_id, "started_at": started, "trigger": trigger,
                  "portfolio_type": "SHADOW"}
        try:
            ff = rs.ExperimentRunStore(gov.runs_dir, schedule.experiment_id).read_stage(rs.STAGE_FINAL_FIT)
            adapters = gov.artifacts.load_bundle(ff["challenger_bundle_hash"])
            active = gov.versions.active_version(spec.strategy_id)
            sr = ShadowRunner(schedule.model_version, adapters, spec.challenger, gov.versions, gov.shadow, active.model_version if active else None, clock=self.ops.clock)
            n = 0
            for t in spec.asset_universe:
                df = source.get_ohlcv(t, spec.dataset.start_date, spec.dataset.end_date, spec.dataset.bar_frequency)
                feats = build_feature_matrix(spec.challenger.feature_set, df)
                for k in range(len(df) - schedule.bars_per_session, len(df)):
                    hist = df["close"].iloc[: k + 1]
                    regime = threshold_regime(hist, spec.challenger.regime.return_window, spec.challenger.regime.vol_window)
                    sr.record_bar(t, feats.iloc[: k + 1], hist, regime.iloc[-1] if len(regime) else None, None, None)
                    n += 1
            record.update(status="COMPLETED", observations=n, finished_at=pd.Timestamp(self.ops.clock()).isoformat())
        except Exception as exc:
            record.update(status="FAILED", error=f"{type(exc).__name__}: {exc}"[:300], observations=0)
        self._sessions.append(record)
        self.ops.audit.record(AuditEventType.SHADOW_UPDATE, "shadow", SYSTEM_VERSION, {"session_id": sid, "model_version": schedule.model_version}, {k: record.get(k) for k in ("status", "observations", "trigger")})
        return record


# ====================================================================== promotion workflow
class PromotionWorkflow:
    """validated candidate -> shadow registration -> shadow observations -> shadow report -> promotion gate -> PROMOTION_PENDING -> explicit approval ->
    new FROZEN_ACTIVE manifest. Every step is an explicit call; NOTHING here promotes on a metric."""

    def __init__(self, ops: OpsContext) -> None:
        self.ops = ops

    def register_shadow(self, model_version: str, actor: str, reason: str = "begin shadow observation") -> None:
        v = self.ops.gov.versions.transition(model_version, ModelState.SHADOW, actor, reason)
        self.ops.audit.record(AuditEventType.MODEL_VALIDATION, "promotion_workflow", SYSTEM_VERSION, {"model_version": model_version}, {"state": v.state.value, "actor": actor})

    def shadow_report(self, model_version: str) -> dict:
        gov = self.ops.gov
        perf = shadow_performance(gov.shadow, model_version)
        v = gov.versions.get(model_version)
        exp = gov.experiments.get(v.experiment_id) if v.experiment_id else None
        return {"reporting_category": "SHADOW", "portfolio_type": "SHADOW", "model_version": model_version, "state": v.state.value, "experiment_id": v.experiment_id,
                "observations": perf.get("observations", 0), "required_observations": exp.spec.promotion.min_shadow_observations if exp else None, "shadow_performance": perf,
                "shadow_sessions": ShadowScheduler(self.ops).sessions(model_version), "note": "hypothetical; not portfolio performance"}

    def gate(self, model_version: str) -> pm.GateReport:
        v = self.ops.gov.versions.get(model_version)
        if not v.experiment_id:
            raise GovernanceError(f"{model_version} has no originating experiment")
        return pm.evaluate_gate(self.ops.gov, v.experiment_id, model_version)

    def request_promotion(self, model_version: str, requested_by: str) -> pm.GateReport:
        v = self.ops.gov.versions.get(model_version)
        if v.experiment_id is None:
            raise GovernanceError(f"{model_version} has no originating experiment; only an experiment-backed candidate can be promoted")
        rep = pm.request_promotion(self.ops.gov, v.experiment_id, model_version, requested_by)
        self.ops.audit.record(AuditEventType.PROMOTION_REQUEST, "promotion_workflow", SYSTEM_VERSION, {"model_version": model_version, "experiment_id": v.experiment_id},
                              {"gate": rep.report_hash(), "requested_by": requested_by})
        return rep

    def approve(self, model_version: str, approver: str, reason: str, configuration_version: str, strategy_version: str) -> pm.ApprovalEvent:
        """The explicit human approval. Requires a registered configuration version and re-verifies the resulting manifest end to end."""
        gov = self.ops.gov
        v = gov.versions.get(model_version)
        if not self.ops.configs.exists(configuration_version):
            raise pm.ActivationRejected(f"configuration {configuration_version!r} is not in the configuration registry")
        ev = pm.approve(gov, model_version, approver, reason, configuration_version, strategy_version, v.experiment_id)  # type: ignore[arg-type]
        res = verify_active_manifest(self.ops, v.strategy_id)
        self.ops.audit.record(AuditEventType.PROMOTION_APPROVAL, "promotion_workflow", SYSTEM_VERSION, {"model_version": model_version, "activation_id": ev.activation_id},
                              {"approver": approver, "new_active_hash": ev.new_active_hash, "previous_active_hash": ev.previous_active_hash, "post_activation_verification_ok": res.ok})
        return ev

    def rollback(self, strategy_id: str, to_version: str, approver: str, reason: str, configuration_version: str) -> pm.ApprovalEvent:
        ev = pm.rollback(self.ops.gov, strategy_id, to_version, approver, reason, configuration_version)
        self.ops.audit.record(AuditEventType.ROLLBACK, "promotion_workflow", SYSTEM_VERSION, {"model_version": to_version, "activation_id": ev.activation_id},
                              {"approver": approver, "previous_active_hash": ev.previous_active_hash, "new_active_hash": ev.new_active_hash})
        return ev

    def next_action(self, model_version: str) -> str:
        """Descriptive only: what a human would do next. Never acts."""
        st = self.ops.gov.versions.get(model_version).state
        return {ModelState.RESEARCH: "run the preregistered experiment", ModelState.CANDIDATE: "await the experiment's research decision",
                ModelState.VALIDATED: "register for shadow observation (register_shadow)", ModelState.SHADOW: "collect shadow observations, verify reproducibility, then request_promotion",
                ModelState.PROMOTION_PENDING: "a named human decides: approve(...) or reject", ModelState.FROZEN_ACTIVE: "active; nothing to do",
                ModelState.SUPERSEDED: "superseded (rollback target only)", ModelState.REJECTED: "terminal: rejected", ModelState.INVALID: "terminal: invalid",
                ModelState.FAILED_VALIDATION: "terminal: failed validation"}[st]


# ====================================================================== governance trace (Phase 10, section 21)
GOVERNANCE_CHAIN = ("EXPERIMENT", "PREREGISTER", "DATASET_LOCK", "LEAKAGE_CHECK", "TRAIN", "VALIDATE", "OOS", "ROBUSTNESS", "CANDIDATE", "SHADOW", "PROMOTION_GATE",
                    "EXPLICIT_APPROVAL", "FROZEN_ACTIVE")


def governance_trace(ops: OpsContext, model_version: str) -> list[dict]:
    """The governed path of one candidate, in order, each step tied to the record that proves it (or `recorded: False`). Read-only."""
    gov = ops.gov
    v = gov.versions.get(model_version)
    trace: list[dict] = []

    def step(name: str, recorded: bool, at: str | None = None, evidence: str = "") -> None:
        trace.append({"step": name, "recorded": bool(recorded), "at": at, "evidence": evidence})

    def hist(state: str) -> str | None:
        return next((h["at"] for h in v.history if h["to"] == state), None)
    exp = gov.experiments.get(v.experiment_id) if v.experiment_id and gov.experiments.exists(v.experiment_id) else None
    store = rs.ExperimentRunStore(gov.runs_dir, exp.experiment_id) if exp else None
    has = lambda stage: bool(store and store.try_read(stage) is not None)  # noqa: E731
    step("EXPERIMENT", exp is not None, exp.created_at if exp else None, exp.experiment_id if exp else "no originating experiment")
    step("PREREGISTER", exp is not None and bool(exp.preregistration_hash), exp.created_at if exp else None, f"hash {exp.preregistration_hash[:12]}" if exp else "")
    step("DATASET_LOCK", has(rs.STAGE_DATASET) and has(rs.STAGE_OOS_LOCK), None, f"{rs.STAGE_OOS_LOCK}, {rs.STAGE_DATASET}")
    step("LEAKAGE_CHECK", has(rs.STAGE_LEAKAGE), None, rs.STAGE_LEAKAGE)
    step("TRAIN", has(rs.STAGE_BASELINE) and has(rs.STAGE_CHALLENGER) and has(rs.STAGE_FINAL_FIT), None, f"{rs.STAGE_BASELINE}, {rs.STAGE_CHALLENGER}, {rs.STAGE_FINAL_FIT}")
    step("VALIDATE", has(rs.STAGE_SELECTION) and has(rs.STAGE_COMPARISON), None, f"{rs.STAGE_SELECTION}, {rs.STAGE_COMPARISON}")
    step("OOS", has(rs.STAGE_OOS), None, rs.STAGE_OOS)
    step("ROBUSTNESS", has(rs.STAGE_ROBUSTNESS) and has(rs.STAGE_STATISTICS), None, f"{rs.STAGE_ROBUSTNESS}, {rs.STAGE_STATISTICS}")
    step("CANDIDATE", v.was_ever(ModelState.CANDIDATE), v.created_at, "model version registered as CANDIDATE")
    step("SHADOW", v.was_ever(ModelState.SHADOW), hist("SHADOW"), f"{gov.shadow.observation_count(model_version)} shadow observation(s)")
    step("PROMOTION_GATE", v.was_ever(ModelState.PROMOTION_PENDING), hist("PROMOTION_PENDING"), "gate report passed and recorded")
    acts = [r for r in gov.manifests.history(v.strategy_id) if r.manifest.model_version == model_version and r.kind == "PROMOTION"]
    step("EXPLICIT_APPROVAL", bool(acts), acts[0].manifest.activated_at if acts else None,
         f"approved by {acts[0].approval.get('approver_name') or acts[0].approval.get('approver')}" if acts else "no approval recorded")
    step("FROZEN_ACTIVE", v.was_ever(ModelState.FROZEN_ACTIVE), hist("FROZEN_ACTIVE"), f"state {v.state.value}")
    assert [t["step"] for t in trace] == list(GOVERNANCE_CHAIN)
    return trace
