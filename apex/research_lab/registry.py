"""Persistent experiment registry with immutable preregistration (spec sections 3, 4, 15, 30, 31).

Event-sourced on an append-only JSONL file, so it survives restarts and can be
audited line by line. The specification stored at preregistration is never
rewritten: `experiment_id = "EXP-" + preregistration_hash[:12]`, the stored spec
is re-hashed on every read (tampering => PreregistrationViolation), and the only
way to change a specification is `amend()`, which creates a NEW experiment that
supersedes the old one and leaves the old record intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from apex.research_lab.common import (
    Clock, DecisionState, ExperimentStatus, GovernanceError, JsonlStore, PreregistrationViolation, SpecError, hash_of, to_plain, utc_now,
)
from apex.research_lab.spec import ExperimentSpec, spec_from_dict, spec_to_dict, validate_spec

_ALLOWED_STATUS = {
    ExperimentStatus.PREREGISTERED: {ExperimentStatus.RUNNING, ExperimentStatus.SUPERSEDED},
    ExperimentStatus.RUNNING: {ExperimentStatus.COMPLETED, ExperimentStatus.FAILED, ExperimentStatus.INVALID},
    ExperimentStatus.FAILED: {ExperimentStatus.RUNNING},  # a failed run may be retried (same spec, same id)
    ExperimentStatus.COMPLETED: set(),
    ExperimentStatus.INVALID: set(),
    ExperimentStatus.SUPERSEDED: set(),
}


@dataclass(frozen=True)
class Experiment:
    """Everything in spec section 3, assembled from the stored preregistration."""
    experiment_id: str
    created_at: str
    created_by: str
    hypothesis: str
    description: str
    experiment_type: str
    strategy_id: str
    parent_strategy_version: str
    candidate_model_version: str
    feature_set_version: str
    dataset_definition: dict
    research_period: dict
    validation_period: dict
    oos_period: dict | None
    prospective_period: dict | None
    asset_universe: tuple[str, ...]
    regime_definition: dict
    objective_metrics: tuple[str, ...]
    transaction_cost_assumptions: dict
    status: ExperimentStatus
    preregistration_hash: str
    code_version: str
    config_version: str
    random_seed: int
    result_summary: dict | None
    experiment_family_id: str
    supersedes: str | None
    amended_by: str | None
    decision: DecisionState | None
    spec: ExperimentSpec


class ExperimentRegistry:
    def __init__(self, path: Path, oos_locks: Any | None = None, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock
        self._oos_locks = oos_locks  # apex.research_lab.datasets.OOSLockRegistry (optional)

    # ------------------------------------------------------------------ writes
    def preregister(self, spec: ExperimentSpec, created_by: str, supersedes: str | None = None) -> Experiment:
        if not created_by.strip():
            raise SpecError("created_by is required")
        problems = validate_spec(spec)
        if problems:
            raise SpecError("invalid experiment specification: " + "; ".join(problems))
        if self._oos_locks is not None:
            # Fitting and selection use the research and validation periods only; they may never touch a locked OOS window.
            for period in (spec.research_period, spec.validation_period):
                self._oos_locks.assert_period_usable(period, spec.asset_universe, purpose="FITTING", experiment_id=None)
        h = spec.preregistration_hash()
        eid = f"EXP-{h[:12]}"
        state = self._replay()
        if eid in state:
            return self._build(state[eid])  # identical specification == same experiment (idempotent)
        self._store.append({
            "event": "PREREGISTERED", "experiment_id": eid, "preregistration_hash": h, "spec": spec_to_dict(spec), "created_at": self._clock().isoformat(),
            "created_by": created_by, "supersedes": supersedes, "family_id": spec.statistics.experiment_family_id,
        })
        return self.get(eid)

    def amend(self, experiment_id: str, new_spec: ExperimentSpec, created_by: str) -> Experiment:
        """Changing a preregistered specification == a NEW experiment. The old
        one is kept intact (marked SUPERSEDED only if it never started)."""
        old = self.get(experiment_id)
        new = self.preregister(new_spec, created_by, supersedes=experiment_id)
        if new.experiment_id == experiment_id:
            return old  # nothing actually changed
        self._store.append({"event": "AMENDED", "experiment_id": experiment_id, "new_experiment_id": new.experiment_id, "at": self._clock().isoformat()})
        if old.status == ExperimentStatus.PREREGISTERED:
            self.set_status(experiment_id, ExperimentStatus.SUPERSEDED, f"amended by {new.experiment_id}")
        return self.get(new.experiment_id)

    def update_spec(self, experiment_id: str, *_: Any, **__: Any) -> None:
        raise PreregistrationViolation(
            f"{experiment_id}: a preregistered specification is immutable; use amend() to create a new experiment"
        )

    def set_status(self, experiment_id: str, status: ExperimentStatus, detail: str = "") -> None:
        cur = self.get(experiment_id).status
        if status not in _ALLOWED_STATUS[cur]:
            raise GovernanceError(f"{experiment_id}: illegal status transition {cur.value} -> {status.value}")
        self._store.append({"event": "STATUS", "experiment_id": experiment_id, "status": status.value, "detail": detail, "at": self._clock().isoformat()})

    def record_result(self, experiment_id: str, summary: dict, decision: DecisionState, result_hash: str) -> None:
        self._store.append({"event": "RESULT", "experiment_id": experiment_id, "summary": to_plain(summary), "decision": decision.value,
                            "result_hash": result_hash, "at": self._clock().isoformat()})

    # ------------------------------------------------------------------ reads
    def _replay(self) -> dict[str, dict]:
        state: dict[str, dict] = {}
        for r in self._store.read_all():
            e = r["event"]
            if e == "PREREGISTERED":
                state[r["experiment_id"]] = {"reg": r, "status": ExperimentStatus.PREREGISTERED, "summary": None, "decision": None, "amended_by": None,
                                             "result_hash": None, "result_at": None, "history": [(r["created_at"], ExperimentStatus.PREREGISTERED.value, "")]}
            elif e == "STATUS":
                state[r["experiment_id"]]["status"] = ExperimentStatus(r["status"])
                state[r["experiment_id"]]["history"].append((r["at"], r["status"], r["detail"]))
            elif e == "RESULT":
                state[r["experiment_id"]]["summary"] = r["summary"]
                state[r["experiment_id"]]["decision"] = DecisionState(r["decision"])
                state[r["experiment_id"]]["result_hash"] = r["result_hash"]
                state[r["experiment_id"]]["result_at"] = r["at"]
            elif e == "AMENDED":
                state[r["experiment_id"]]["amended_by"] = r["new_experiment_id"]
        return state

    def _build(self, s: dict) -> Experiment:
        r = s["reg"]
        spec = spec_from_dict(r["spec"])
        if spec.preregistration_hash() != r["preregistration_hash"] or hash_of(r["spec"]) != hash_of(spec_to_dict(spec)):
            raise PreregistrationViolation(f"{r['experiment_id']}: stored specification no longer matches its preregistration hash (tampered or lossy)")
        d = r["spec"]
        return Experiment(
            experiment_id=r["experiment_id"], created_at=r["created_at"], created_by=r["created_by"], hypothesis=spec.hypothesis, description=spec.description,
            experiment_type=spec.experiment_type.value, strategy_id=spec.strategy_id, parent_strategy_version=spec.parent_strategy_version,
            candidate_model_version=spec.candidate_model_version, feature_set_version=spec.challenger.feature_set.feature_set_version,
            dataset_definition=d["dataset"], research_period=d["research_period"], validation_period=d["validation_period"], oos_period=d.get("oos_period"),
            prospective_period=d.get("prospective_period"), asset_universe=spec.asset_universe, regime_definition=d["regime_definition"],
            objective_metrics=spec.objective_metrics, transaction_cost_assumptions=to_plain(spec.transaction_cost_assumptions), status=s["status"],
            preregistration_hash=r["preregistration_hash"], code_version=spec.code_version, config_version=spec.config_version, random_seed=spec.random_seed,
            result_summary=s["summary"], experiment_family_id=spec.statistics.experiment_family_id, supersedes=r.get("supersedes"),
            amended_by=s["amended_by"], decision=s["decision"], spec=spec,
        )

    def get(self, experiment_id: str) -> Experiment:
        state = self._replay()
        if experiment_id not in state:
            raise GovernanceError(f"unknown experiment {experiment_id}")
        return self._build(state[experiment_id])

    def exists(self, experiment_id: str) -> bool:
        return experiment_id in self._replay()

    def all(self) -> list[Experiment]:
        return [self._build(s) for s in self._replay().values()]

    def verify_preregistration(self, experiment_id: str) -> str:
        """Re-derives the hash from the stored spec (via `get`); returns it or raises."""
        return self.get(experiment_id).preregistration_hash

    def result_hash(self, experiment_id: str) -> str | None:
        return self._replay()[experiment_id]["result_hash"]

    def result_at(self, experiment_id: str) -> str | None:
        return self._replay()[experiment_id]["result_at"]

    def started_at(self, experiment_id: str) -> str | None:
        return next((at for at, st, _ in self._replay()[experiment_id]["history"] if st == ExperimentStatus.RUNNING.value), None)

    def status_history(self, experiment_id: str) -> list[tuple[str, str, str]]:
        return list(self._replay()[experiment_id]["history"])

    def family(self, family_id: str) -> list[Experiment]:
        return [e for e in self.all() if e.experiment_family_id == family_id]

    def family_hypothesis_count(self, family_id: str, up_to: str | None = None) -> int:
        """Total hypotheses ever preregistered in the family (counting untested,
        failed and rejected ones -- the count never depends on outcomes)."""
        exps = self.family(family_id)
        if up_to is not None:
            exps = [e for e in exps if pd.Timestamp(e.created_at) <= pd.Timestamp(up_to)]
        return sum(e.spec.statistics.n_hypotheses for e in exps)

    def torn_tail(self) -> bool:
        self._store.read_all()
        return bool(self._store.corrupt_lines)
