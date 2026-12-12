"""System health model (Phase 9, sections 11, 12, 15).

Fourteen components, each with status / last_success / last_error / last_heartbeat / version.
State changes are APPEND-ONLY events (`health_events.jsonl`); current state is rebuilt from the
events on load, so health survives restarts. A component that has sent heartbeats and then goes
quiet for longer than its timeout becomes STALE (HEARTBEAT_MISSED). Errors are redacted before storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping

import pandas as pd

from apex.ops.secrets import redact
from apex.research_lab.common import Clock, JsonlStore, utc_now


class ComponentStatus(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    STALE = "STALE"
    FAILED = "FAILED"
    DISABLED = "DISABLED"


class HealthEventType(str, Enum):
    COMPONENT_HEALTH_CHANGED = "COMPONENT_HEALTH_CHANGED"
    COMPONENT_FAILURE = "COMPONENT_FAILURE"
    COMPONENT_RECOVERED = "COMPONENT_RECOVERED"
    HEARTBEAT_MISSED = "HEARTBEAT_MISSED"
    STORAGE_FAILURE = "STORAGE_FAILURE"
    MANIFEST_FAILURE = "MANIFEST_FAILURE"
    DATA_FEED_FAILURE = "DATA_FEED_FAILURE"
    RESEARCH_WORKER_FAILURE = "RESEARCH_WORKER_FAILURE"


COMPONENTS = (
    "data_feed", "feature_engine", "signal_engine", "portfolio_engine", "entry_engine", "exit_engine", "execution_simulator", "research_worker",
    "research_queue", "storage", "performance_engine", "reporting", "base44_sync", "active_manifest", "risk_engine",
)
# The paper engine cannot trade safely without these; everything else degrades gracefully (see apex.ops.degraded).
PAPER_CRITICAL = ("active_manifest", "portfolio_engine", "storage")
_SPECIFIC_FAILURE = {"data_feed": HealthEventType.DATA_FEED_FAILURE, "storage": HealthEventType.STORAGE_FAILURE, "active_manifest": HealthEventType.MANIFEST_FAILURE,
                     "research_worker": HealthEventType.RESEARCH_WORKER_FAILURE}
_BAD = {ComponentStatus.FAILED, ComponentStatus.STALE, ComponentStatus.DEGRADED}


@dataclass
class ComponentHealth:
    name: str
    status: ComponentStatus = ComponentStatus.HEALTHY
    last_success: str | None = None
    last_error: str | None = None
    last_heartbeat: str | None = None
    version: str = ""


class HealthRegistry:
    def __init__(self, path: Path, clock: Clock = utc_now, versions: Mapping[str, str] | None = None, heartbeat_timeouts: Mapping[str, float] | None = None,
                 env: Mapping[str, str] | None = None, components: tuple[str, ...] = COMPONENTS) -> None:
        """`components` defaults to the paper/research `COMPONENTS` tuple (every existing caller keeps that exact set,
        unchanged); a separate, independent registry over a DIFFERENT component list (e.g. Phase 17's integration
        sub-systems) can be built by passing its own tuple and its own `path`, without touching this one or its tests."""
        self._store = JsonlStore(path)
        self._clock = clock
        self._versions = dict(versions or {})
        self._timeouts = dict(heartbeat_timeouts or {})
        self._env = env
        self._components = tuple(components)
        self._state: dict[str, ComponentHealth] = {c: ComponentHealth(c, version=self._versions.get(c, "")) for c in self._components}
        self._replay()

    # ------------------------------------------------------------------ persistence
    def _replay(self) -> None:
        for r in self._store.read_all():
            c = self._state.setdefault(r["component"], ComponentHealth(r["component"]))
            if r["event_type"] in ("HEARTBEAT",):
                c.last_heartbeat = r["at"]
                continue
            if r["event_type"] == "SUCCESS":
                c.last_success = r["at"]
                continue
            c.status = ComponentStatus(r["status"])
            if r.get("error"):
                c.last_error = r["error"]

    def _emit(self, event_type: str, component: str, status: ComponentStatus, error: str | None = None, extra: dict | None = None) -> None:
        self._store.append({"event_type": event_type, "component": component, "status": status.value, "at": pd.Timestamp(self._clock()).isoformat(),
                            "error": redact(error, self._env) if error else None, "version": self._state[component].version, **(extra or {})})

    def _set_status(self, name: str, new: ComponentStatus, error: str | None = None) -> None:
        c = self._state[name]
        old = c.status
        if error:
            c.last_error = redact(error, self._env)
        if new == old:
            return
        c.status = new
        self._emit(HealthEventType.COMPONENT_HEALTH_CHANGED.value, name, new, error, {"previous": old.value})
        if new in (ComponentStatus.FAILED, ComponentStatus.STALE):
            kind = _SPECIFIC_FAILURE.get(name, HealthEventType.COMPONENT_FAILURE)
            self._emit(kind.value, name, new, error)
            if kind != HealthEventType.COMPONENT_FAILURE and new == ComponentStatus.FAILED:
                self._emit(HealthEventType.COMPONENT_FAILURE.value, name, new, error)
        if old in _BAD and new == ComponentStatus.HEALTHY:
            self._emit(HealthEventType.COMPONENT_RECOVERED.value, name, new)

    # ------------------------------------------------------------------ reporting API
    def _get(self, name: str) -> ComponentHealth:
        if name not in self._state:
            raise KeyError(f"unknown component {name!r}")
        return self._state[name]

    def report_success(self, name: str) -> None:
        c = self._get(name)
        if c.status == ComponentStatus.DISABLED:
            return
        c.last_success = pd.Timestamp(self._clock()).isoformat()
        self._store.append({"event_type": "SUCCESS", "component": name, "at": c.last_success})
        self._set_status(name, ComponentStatus.HEALTHY)

    def report_error(self, name: str, error: str, status: ComponentStatus = ComponentStatus.FAILED) -> None:
        if self._get(name).status != ComponentStatus.DISABLED:
            self._set_status(name, status, error)

    def report_degraded(self, name: str, reason: str) -> None:
        self.report_error(name, reason, ComponentStatus.DEGRADED)

    def heartbeat(self, name: str) -> None:
        c = self._get(name)
        if c.status == ComponentStatus.DISABLED:
            return
        c.last_heartbeat = pd.Timestamp(self._clock()).isoformat()
        self._store.append({"event_type": "HEARTBEAT", "component": name, "at": c.last_heartbeat})
        if c.status == ComponentStatus.STALE:
            self._set_status(name, ComponentStatus.HEALTHY)

    def disable(self, name: str, reason: str = "") -> None:
        self._get(name)
        self._set_status(name, ComponentStatus.DISABLED, reason or None)

    def enable(self, name: str) -> None:
        if self._get(name).status == ComponentStatus.DISABLED:
            self._set_status(name, ComponentStatus.HEALTHY)

    def timeout_of(self, name: str) -> float | None:
        return self._timeouts.get(name)

    def check_heartbeats(self, now: pd.Timestamp | None = None) -> list[str]:
        """Marks components STALE when their last heartbeat is older than their timeout. Returns the newly stale ones."""
        now = pd.Timestamp(now if now is not None else self._clock())
        stale: list[str] = []
        for name, timeout in self._timeouts.items():
            c = self._get(name)
            if c.status in (ComponentStatus.DISABLED, ComponentStatus.FAILED) or c.last_heartbeat is None:
                continue
            age = (now - pd.Timestamp(c.last_heartbeat)).total_seconds()
            if age > timeout and c.status != ComponentStatus.STALE:
                self._emit(HealthEventType.HEARTBEAT_MISSED.value, name, c.status, f"no heartbeat for {age:.0f}s (timeout {timeout:.0f}s)", {"age_seconds": age})
                self._set_status(name, ComponentStatus.STALE, f"heartbeat older than {timeout:.0f}s")
                stale.append(name)
        return stale

    # ------------------------------------------------------------------ views
    def component(self, name: str) -> ComponentHealth:
        return self._get(name)

    def status_of(self, name: str) -> ComponentStatus:
        return self._get(name).status

    def snapshot(self) -> dict[str, dict]:
        return {n: {"status": c.status.value, "last_success": c.last_success, "last_error": c.last_error, "last_heartbeat": c.last_heartbeat, "version": c.version}
                for n, c in self._state.items()}

    def degraded_components(self) -> list[str]:
        return [n for n, c in self._state.items() if c.status in (ComponentStatus.DEGRADED, ComponentStatus.STALE, ComponentStatus.FAILED)]

    def events(self, event_type: HealthEventType | None = None) -> list[dict]:
        return [r for r in self._store.read_all() if r["event_type"] not in ("SUCCESS", "HEARTBEAT") and (event_type is None or r["event_type"] == event_type.value)]

    def set_version(self, name: str, version: str) -> None:
        self._get(name).version = version
