"""Research triggers and the persistent research queue (spec sections 18-19).

A trigger may CREATE A RESEARCH TASK. It can never modify the active strategy:
the only thing this module writes is queue records. Tasks are restart-safe:
the queue is an append-only JSONL event log replayed on load; a task left RUNNING
by a crash is re-queued by `recover_interrupted()` (up to a bounded number of attempts).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


from apex.research_lab.common import Clock, JsonlStore, TaskStatus, TriggerType, hash_of, to_plain, utc_now
from apex.research_lab.drift import ResearchEvent

_SEVERITY_PRIORITY = {"HIGH": 1, "MODERATE": 2, "LOW": 3, "NONE": 9}
_SEVERITY_RANK = {"NONE": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3}

_HYPOTHESIS = {
    TriggerType.FEATURE_DRIFT: "The distribution of model inputs has shifted versus the reference window; a feature or model revision may be warranted.",
    TriggerType.PERFORMANCE_DRIFT: "Recent prospective performance differs from the stated baseline; investigate whether a model, cost or regime change explains it.",
    TriggerType.TRADE_FREQUENCY_DRIFT: "Trade frequency differs from the baseline; investigate signal, gating or data changes.",
    TriggerType.REGIME_DRIFT: "The regime mix or volatility environment differs from the reference window; regime-conditional behaviour may need re-examination.",
    TriggerType.COST_DRIFT: "Observed transaction/spread costs differ from the assumed cost model; re-test cost sensitivity.",
    TriggerType.LIQUIDITY_DRIFT: "Volume/liquidity conditions differ from the reference window; re-test capacity and cost assumptions.",
    TriggerType.MODEL_CONFIDENCE_DRIFT: "Model confidence / prediction distribution differs from the reference window; investigate calibration.",
    TriggerType.NEW_ASSET_REQUEST: "The frozen configuration may generalise to the requested additional asset.",
}


@dataclass(frozen=True)
class ResearchTrigger:
    trigger_type: TriggerType
    priority: int
    hypothesis: str
    source_event: dict
    source_event_id: str
    target: str


def trigger_from_event(event: ResearchEvent, min_severity: str = "MODERATE") -> ResearchTrigger | None:
    """Only events at or above `min_severity` become research tasks (a LOW blip is logged, not queued)."""
    if _SEVERITY_RANK.get(event.severity, 0) < _SEVERITY_RANK[min_severity]:
        return None
    tt = TriggerType(event.trigger_type)
    return ResearchTrigger(tt, _SEVERITY_PRIORITY[event.severity], f"{_HYPOTHESIS[tt]} [{event.target}]", to_plain(event), event.event_id, event.target)


def new_asset_request(ticker: str, requested_by: str, rationale: str) -> ResearchTrigger:
    src = {"ticker": ticker, "requested_by": requested_by, "rationale": rationale}
    return ResearchTrigger(TriggerType.NEW_ASSET_REQUEST, 2, f"{_HYPOTHESIS[TriggerType.NEW_ASSET_REQUEST]} [{ticker}]", src, "REQ-" + hash_of(src)[:12], ticker)


@dataclass
class ResearchTask:
    task_id: str
    trigger_type: str
    priority: int
    hypothesis: str
    source_event: dict
    created_at: str
    status: TaskStatus
    experiment_id: str | None
    target: str = ""
    attempts: int = 0
    last_error: str | None = None
    detail: str = ""


class ResearchQueue:
    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(path)
        self._clock = clock

    def enqueue(self, trigger: ResearchTrigger) -> ResearchTask:
        """Idempotent by source event; an open task for the same trigger+target absorbs repeats."""
        tasks = self._replay()
        tid = "TASK-" + hash_of({"t": trigger.trigger_type.value, "e": trigger.source_event_id})[:12]
        if tid in tasks:
            return tasks[tid]
        for t in tasks.values():
            if t.trigger_type == trigger.trigger_type.value and t.target == trigger.target and t.status in (TaskStatus.QUEUED, TaskStatus.RUNNING):
                return t
        self._store.append({"event": "ENQUEUED", "task_id": tid, "trigger_type": trigger.trigger_type.value, "priority": trigger.priority, "hypothesis": trigger.hypothesis,
                            "source_event": to_plain(trigger.source_event), "target": trigger.target, "at": self._clock().isoformat()})
        return self._replay()[tid]

    def _replay(self) -> dict[str, ResearchTask]:
        tasks: dict[str, ResearchTask] = {}
        for r in self._store.read_all():
            e = r["event"]
            if e == "ENQUEUED":
                tasks[r["task_id"]] = ResearchTask(r["task_id"], r["trigger_type"], r["priority"], r["hypothesis"], r["source_event"], r["at"], TaskStatus.QUEUED, None, r["target"])
                continue
            t = tasks[r["task_id"]]
            if e == "CLAIMED":
                t.status, t.attempts = TaskStatus.RUNNING, t.attempts + 1
            elif e == "LINKED":
                t.experiment_id = r["experiment_id"]
            elif e in ("COMPLETED", "FAILED", "REJECTED"):
                t.status, t.detail = TaskStatus(e), r.get("detail", "")
                t.last_error = r.get("error", t.last_error)
            elif e == "REQUEUED":
                t.status, t.detail = TaskStatus.QUEUED, r.get("detail", "")
        return tasks

    def get(self, task_id: str) -> ResearchTask:
        return self._replay()[task_id]

    def all(self) -> list[ResearchTask]:
        return list(self._replay().values())

    def running_count(self) -> int:
        return sum(1 for t in self._replay().values() if t.status == TaskStatus.RUNNING)

    def claim_next(self, max_parallel: int = 1) -> ResearchTask | None:
        tasks = self._replay()
        if sum(1 for t in tasks.values() if t.status == TaskStatus.RUNNING) >= max_parallel:
            return None
        queued = sorted((t for t in tasks.values() if t.status == TaskStatus.QUEUED), key=lambda t: (t.priority, t.created_at, t.task_id))
        if not queued:
            return None
        t = queued[0]
        self._store.append({"event": "CLAIMED", "task_id": t.task_id, "at": self._clock().isoformat()})
        return self._replay()[t.task_id]

    def link_experiment(self, task_id: str, experiment_id: str) -> None:
        self._store.append({"event": "LINKED", "task_id": task_id, "experiment_id": experiment_id, "at": self._clock().isoformat()})

    def complete(self, task_id: str, detail: str = "") -> None:
        self._store.append({"event": "COMPLETED", "task_id": task_id, "detail": detail, "at": self._clock().isoformat()})

    def fail(self, task_id: str, error: str) -> None:
        self._store.append({"event": "FAILED", "task_id": task_id, "error": error, "detail": error, "at": self._clock().isoformat()})

    def reject(self, task_id: str, detail: str) -> None:
        self._store.append({"event": "REJECTED", "task_id": task_id, "detail": detail, "at": self._clock().isoformat()})

    def recover_interrupted(self, max_attempts: int = 3) -> list[str]:
        """Tasks left RUNNING by a crash go back to QUEUED (same task, same experiment id); after `max_attempts` they FAIL."""
        recovered: list[str] = []
        for t in self._replay().values():
            if t.status == TaskStatus.RUNNING:
                if t.attempts >= max_attempts:
                    self.fail(t.task_id, f"interrupted {t.attempts} times; giving up")
                else:
                    self._store.append({"event": "REQUEUED", "task_id": t.task_id, "detail": "recovered after interruption", "at": self._clock().isoformat()})
                    recovered.append(t.task_id)
        return recovered


class ResearchPlaybook:
    """Human-defined mapping trigger type -> experiment specification factory. The automation can only ever run
    experiments a person pre-approved here; it cannot invent a challenger."""

    def __init__(self) -> None:
        self._factories: dict[TriggerType, Callable[[ResearchTask], Any]] = {}

    def register(self, trigger_type: TriggerType, factory: Callable[[ResearchTask], Any]) -> None:
        self._factories[trigger_type] = factory

    def spec_for(self, task: ResearchTask) -> Any | None:
        f = self._factories.get(TriggerType(task.trigger_type))
        return f(task) if f else None
