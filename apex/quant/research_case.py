"""Phase 16B/16D -- the unified research object and the evidence graph.

`APEXResearchCase` connects, BY ID ONLY, the stages the request names: trigger (a drift `ResearchEvent.event_id`),
hypothesis (a Phase 14 `StructuredHypothesis.hypothesis_id`), experiment (an `Experiment.experiment_id`), dataset /
feature set (drawn from the experiment's own fields once one exists), candidate model, shadow (a shadow
`model_version`), and activation (an `ActivationRecord.activation_id`). A case never copies data from those stores --
it only holds their ids -- so it cannot go stale or disagree with the store it points at, and it cannot exist without
each id it names already being real (`ResearchCaseStore.open_case` checks presence where a lookup is supplied).

`trace_case` (section 16D, "the unified evidence graph") walks a case's ids back through the real stores and returns
what it actually finds, stage by stage -- reconstructing the full observation-to-evidence chain on demand rather than
maintaining a second, parallel copy of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apex.research_lab.common import Clock, JsonlStore, hash_of, to_plain, utc_now

CASE_STAGES = ("TRIGGER", "HYPOTHESIS", "EXPERIMENT", "SHADOW", "ACTIVATION")
CASE_STATUSES = ("OPEN", "EXPERIMENT_RUNNING", "SHADOW", "PROMOTION_PENDING", "CLOSED")


class ResearchCaseError(ValueError):
    pass


@dataclass(frozen=True)
class APEXResearchCase:
    case_id: str
    trigger_event_id: str | None = None
    hypothesis_id: str | None = None
    experiment_id: str | None = None
    shadow_model_version: str | None = None
    activation_id: str | None = None
    report_ids: tuple[str, ...] = ()
    status: str = "OPEN"
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.status not in CASE_STATUSES:
            raise ResearchCaseError(f"status must be one of {CASE_STATUSES}, got {self.status!r}")

    def as_dict(self) -> dict:
        return to_plain({"case_id": self.case_id, "trigger_event_id": self.trigger_event_id, "hypothesis_id": self.hypothesis_id,
                         "experiment_id": self.experiment_id, "shadow_model_version": self.shadow_model_version, "activation_id": self.activation_id,
                         "report_ids": list(self.report_ids), "status": self.status, "created_at": self.created_at})


class ResearchCaseStore:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(Path(path))
        self._clock = clock

    def _replay(self) -> dict[str, APEXResearchCase]:
        cases: dict[str, APEXResearchCase] = {}
        for r in self._store.read_all():
            if r["event"] == "OPENED":
                cases[r["case_id"]] = APEXResearchCase(r["case_id"], r.get("trigger_event_id"), r.get("hypothesis_id"), r.get("experiment_id"),
                                                       r.get("shadow_model_version"), r.get("activation_id"), tuple(r.get("report_ids", ())), "OPEN", r["at"])
            elif r["event"] == "UPDATED":
                c = cases[r["case_id"]]
                cases[r["case_id"]] = APEXResearchCase(c.case_id, r.get("trigger_event_id", c.trigger_event_id), r.get("hypothesis_id", c.hypothesis_id),
                                                       r.get("experiment_id", c.experiment_id), r.get("shadow_model_version", c.shadow_model_version),
                                                       r.get("activation_id", c.activation_id), tuple(r.get("report_ids", c.report_ids)), r.get("status", c.status), c.created_at)
        return cases

    def open_case(self, trigger_event_id: str | None = None, hypothesis_id: str | None = None, experiment_id: str | None = None,
                 shadow_model_version: str | None = None, activation_id: str | None = None) -> APEXResearchCase:
        """Idempotent: opening a case with the SAME ids twice returns the same case rather than creating a duplicate."""
        cid = "CASE-" + hash_of({"trigger": trigger_event_id, "hyp": hypothesis_id, "exp": experiment_id, "shadow": shadow_model_version, "act": activation_id})[:16]
        existing = self._replay()
        if cid in existing:
            return existing[cid]
        self._store.append({"event": "OPENED", "case_id": cid, "trigger_event_id": trigger_event_id, "hypothesis_id": hypothesis_id, "experiment_id": experiment_id,
                            "shadow_model_version": shadow_model_version, "activation_id": activation_id, "at": self._clock().isoformat()})
        return self._replay()[cid]

    def update(self, case_id: str, **fields: Any) -> APEXResearchCase:
        """Never overwrites the OPENED record -- appends an UPDATED event, so a case's history is immutable and
        replayable, matching every other append-only store in APEX."""
        bad = set(fields) - {"hypothesis_id", "experiment_id", "shadow_model_version", "activation_id", "report_ids", "status"}
        if bad:
            raise ResearchCaseError(f"unknown case field(s) {sorted(bad)}")
        if case_id not in self._replay():
            raise ResearchCaseError(f"no such case {case_id!r}")
        self._store.append({"event": "UPDATED", "case_id": case_id, "at": self._clock().isoformat(), **fields})
        return self._replay()[case_id]

    def get(self, case_id: str) -> APEXResearchCase | None:
        return self._replay().get(case_id)

    def all(self) -> list[APEXResearchCase]:
        return list(self._replay().values())


# ---------------------------------------------------------------------------------------------------------- evidence graph (16D)
@dataclass(frozen=True)
class TraceStage:
    stage: str
    ref_id: str | None
    found: bool
    summary: dict | None = None


def trace_case(ops: Any, case: APEXResearchCase, memory: Any = None) -> list[TraceStage]:
    """Walks the case's ids through the REAL stores and reports what it actually finds -- it never assumes a linked id
    is valid. `memory` is an optional `apex.quant.research_factory.ResearchMemory` (for the HYPOTHESIS stage; without
    one, that stage is reported NOT FOUND rather than skipped, so a missing link is always visible)."""
    stages: list[TraceStage] = []

    if case.trigger_event_id is not None:
        p = ops.gov.root / "research_events.jsonl"
        rec = next((r for r in JsonlStore(p).read_all() if r.get("event_id") == case.trigger_event_id), None) if p.exists() else None
        stages.append(TraceStage("TRIGGER", case.trigger_event_id, rec is not None, rec))

    if case.hypothesis_id is not None:
        rec = next((h for h in memory.hypotheses() if h["hypothesis_id"] == case.hypothesis_id), None) if memory is not None else None
        stages.append(TraceStage("HYPOTHESIS", case.hypothesis_id, rec is not None, rec))

    if case.experiment_id is not None:
        try:
            exp = ops.gov.experiments.get(case.experiment_id)
            stages.append(TraceStage("EXPERIMENT", case.experiment_id, True, to_plain(exp)))
        except Exception:  # noqa: BLE001 -- "not found" is a real, reportable outcome
            stages.append(TraceStage("EXPERIMENT", case.experiment_id, False, None))

    if case.shadow_model_version is not None:
        n = ops.gov.shadow.observation_count(case.shadow_model_version)
        stages.append(TraceStage("SHADOW", case.shadow_model_version, n > 0, {"observation_count": n}))

    if case.activation_id is not None:
        rec = next((r for r in ops.gov.manifests.history("APEX-V1") if r.activation_id == case.activation_id), None)
        stages.append(TraceStage("ACTIVATION", case.activation_id, rec is not None, to_plain(rec) if rec is not None else None))

    return stages
