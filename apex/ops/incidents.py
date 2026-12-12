"""Incident log, correction records and alerts for prospective operation (Phase 11, sections 8, 22, 23, 31, 32).

* An INCIDENT is a structured, append-only, hash-chained record (`incident_id, timestamp, session_id, component, severity, description, impact, action_taken,
  affected_records, resolution`) classified as DATA / ACCOUNTING / EXECUTION / RISK / MODEL / RESEARCH / INFRASTRUCTURE / REPORTING, and separately as
  IMPLEMENTATION_BUG / DATA_ISSUE / OPERATIONAL_ISSUE / RESEARCH_OBSERVATION. Opening and resolving are separate events; nothing is ever edited or deleted.
* A CORRECTION is how a closed session's evidence is amended: the original stays byte-for-byte, a correction record names the affected sessions and points at
  separately recalculated analytics. It never rewrites anything.
* An ALERT is a serious OPERATIONAL condition (manifest invalid, data stale, accounting / reconciliation failure, risk halt, process / storage failure, research
  isolation failure, paper-only safety failure). An ordinary market loss is not an alert and has no alert kind at all. Alerts are configurable (enabled, severity)
  and delivered to a local log plus an optional notifier callable; delivery can never raise into the session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.secrets import redact
from apex.research_lab.common import IntegrityError, JsonlStore, canonical_json, hash_of, to_plain

GENESIS = "0" * 64


class IncidentClass(str, Enum):
    DATA = "DATA"
    ACCOUNTING = "ACCOUNTING"
    EXECUTION = "EXECUTION"
    RISK = "RISK"
    MODEL = "MODEL"
    RESEARCH = "RESEARCH"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    REPORTING = "REPORTING"


class IssueType(str, Enum):
    IMPLEMENTATION_BUG = "IMPLEMENTATION_BUG"
    DATA_ISSUE = "DATA_ISSUE"
    OPERATIONAL_ISSUE = "OPERATIONAL_ISSUE"
    RESEARCH_OBSERVATION = "RESEARCH_OBSERVATION"


class Severity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"  # entries stay halted and the next session refuses to start until this is resolved by a named human


@dataclass(frozen=True)
class Incident:
    incident_id: str
    timestamp: str
    session_id: str | None
    component: str
    incident_class: str
    issue_type: str
    severity: str
    description: str
    impact: str
    action_taken: str
    affected_records: list
    resolution: str | None = None
    resolved_at: str | None = None
    resolved_by: str | None = None
    status: str = "OPEN"


class IncidentLog:
    """`<home>/prospective/incidents.jsonl`: OPENED / RESOLVED events, each linking to the previous by hash."""

    def __init__(self, ops: OpsContext, path: Path | None = None) -> None:
        self.ops = ops
        self._store = JsonlStore(path or (ops.root / "prospective" / "incidents.jsonl"))

    # ------------------------------------------------------------------ chain
    def _tail(self) -> tuple[int, str]:
        rows = self._store.read_all()
        return (rows[-1]["seq"], rows[-1]["hash"]) if rows else (0, GENESIS)

    def _append(self, body: dict) -> dict:
        seq, prev = self._tail()
        body = {"seq": seq + 1, "at": pd.Timestamp(self.ops.clock()).isoformat(), **body, "prev_hash": prev}
        rec = {**body, "hash": hash_of(body)}
        self._store.append(rec)
        return rec

    def verify_chain(self) -> bool:
        prev = GENESIS
        for i, r in enumerate(self._store.read_all()):
            body = {k: v for k, v in r.items() if k != "hash"}
            if r["seq"] != i + 1 or body["prev_hash"] != prev or hash_of(body) != r["hash"]:
                raise IntegrityError(f"incident log tampered at record {i + 1}")
            prev = r["hash"]
        return True

    # ------------------------------------------------------------------ API
    def open(self, component: str, incident_class: IncidentClass, issue_type: IssueType, severity: Severity, description: str, impact: str = "", action_taken: str = "",
             session_id: str | None = None, affected_records: list | None = None, dedupe_key: str | None = None) -> Incident:
        """`dedupe_key` makes opening idempotent (a recovery replay or a retried close never opens the same incident twice)."""
        env = self.ops.env
        key = dedupe_key or hash_of([component, incident_class.value, session_id, description])[:12]
        iid = f"INC-{key}"
        existing = self.get(iid)
        if existing is not None:
            return existing
        self._append({"event": "OPENED", "incident_id": iid, "session_id": session_id, "component": component, "incident_class": incident_class.value, "issue_type": issue_type.value,
                      "severity": severity.value, "description": redact(description, env), "impact": redact(impact, env), "action_taken": redact(action_taken, env),
                      "affected_records": to_plain(affected_records or [])})
        self.ops.audit.record(AuditEventType.SYSTEM_FAILURE if severity in (Severity.ERROR, Severity.CRITICAL) else AuditEventType.RISK_WARNING, "incident", SYSTEM_VERSION,
                              {"incident_id": iid, "session_id": session_id, "class": incident_class.value}, {"severity": severity.value, "description": redact(description, env)[:200]},
                              "ERROR" if severity in (Severity.ERROR, Severity.CRITICAL) else "WARNING")
        return self.get(iid)  # type: ignore[return-value]

    def resolve(self, incident_id: str, resolved_by: str, resolution: str) -> Incident:
        if not resolved_by.strip() or not resolution.strip():
            raise ValueError("resolving an incident requires a named person and a resolution")
        inc = self.get(incident_id)
        if inc is None:
            raise KeyError(incident_id)
        if inc.status == "RESOLVED":
            return inc
        self._append({"event": "RESOLVED", "incident_id": incident_id, "resolved_by": resolved_by, "resolution": redact(resolution, self.ops.env)})
        return self.get(incident_id)  # type: ignore[return-value]

    def all(self) -> list[Incident]:
        state: dict[str, dict] = {}
        for r in self._store.read_all():
            if r["event"] == "OPENED":
                state[r["incident_id"]] = {"timestamp": r["at"], **{k: r[k] for k in ("incident_id", "session_id", "component", "incident_class", "issue_type", "severity", "description",
                                                                                     "impact", "action_taken", "affected_records")}}
            elif r["event"] == "RESOLVED" and r["incident_id"] in state:
                state[r["incident_id"]].update(resolution=r["resolution"], resolved_at=r["at"], resolved_by=r["resolved_by"], status="RESOLVED")
        return [Incident(**v) for v in state.values()]

    def get(self, incident_id: str) -> Incident | None:
        return next((i for i in self.all() if i.incident_id == incident_id), None)

    def open_incidents(self, min_severity: Severity = Severity.INFO) -> list[Incident]:
        order = [s.value for s in Severity]
        return [i for i in self.all() if i.status == "OPEN" and order.index(i.severity) >= order.index(min_severity.value)]

    def blocking(self) -> list[Incident]:
        """Unresolved CRITICAL incidents: explicit human validation is required before another session may start."""
        return self.open_incidents(Severity.CRITICAL)


# ====================================================================== corrections (section 23)
class CorrectionLog:
    def __init__(self, ops: OpsContext) -> None:
        self.ops = ops
        self._store = JsonlStore(ops.root / "prospective" / "corrections.jsonl")

    def record(self, affected_sessions: list[str], description: str, recorded_by: str, corrected_analytics_path: str | None = None, incident_id: str | None = None) -> dict:
        """Amend a closed session WITHOUT touching it: the original evidence stays as it was, this record says what was wrong, which sessions it affects and where the
        separately recalculated analytics live."""
        if not affected_sessions or not recorded_by.strip() or not description.strip():
            raise ValueError("a correction needs affected sessions, a description and a named person")
        n = len(self._store.read_all()) + 1
        rec = {"correction_id": f"COR-{n:04d}", "at": pd.Timestamp(self.ops.clock()).isoformat(), "affected_sessions": sorted(affected_sessions), "description": redact(description, self.ops.env),
               "recorded_by": recorded_by, "original_evidence": "PRESERVED_UNCHANGED", "corrected_analytics_path": corrected_analytics_path, "incident_id": incident_id}
        self._store.append({**rec, "hash": hash_of(rec)})
        return rec

    def all(self) -> list[dict]:
        return self._store.read_all()

    def for_session(self, session_id: str) -> list[dict]:
        return [c for c in self.all() if session_id in c["affected_sessions"]]


# ====================================================================== alerts (section 31)
ALERT_KINDS = ("MANIFEST_INVALID", "DATA_STALE", "ACCOUNTING_MISMATCH", "RECONCILIATION_FAILURE", "RISK_HALT", "PROCESS_FAILURE", "STORAGE_FAILURE",
               "RESEARCH_ISOLATION_FAILURE", "PAPER_ONLY_SAFETY_FAILURE")
DEFAULT_SEVERITY = {"MANIFEST_INVALID": "CRITICAL", "DATA_STALE": "WARNING", "ACCOUNTING_MISMATCH": "CRITICAL", "RECONCILIATION_FAILURE": "CRITICAL", "RISK_HALT": "ERROR",
                    "PROCESS_FAILURE": "ERROR", "STORAGE_FAILURE": "CRITICAL", "RESEARCH_ISOLATION_FAILURE": "CRITICAL", "PAPER_ONLY_SAFETY_FAILURE": "CRITICAL"}
KIND_CLASS = {"MANIFEST_INVALID": (IncidentClass.MODEL, IssueType.OPERATIONAL_ISSUE), "DATA_STALE": (IncidentClass.DATA, IssueType.DATA_ISSUE),
              "ACCOUNTING_MISMATCH": (IncidentClass.ACCOUNTING, IssueType.IMPLEMENTATION_BUG), "RECONCILIATION_FAILURE": (IncidentClass.ACCOUNTING, IssueType.IMPLEMENTATION_BUG),
              "RISK_HALT": (IncidentClass.RISK, IssueType.OPERATIONAL_ISSUE), "PROCESS_FAILURE": (IncidentClass.INFRASTRUCTURE, IssueType.OPERATIONAL_ISSUE),
              "STORAGE_FAILURE": (IncidentClass.INFRASTRUCTURE, IssueType.OPERATIONAL_ISSUE), "RESEARCH_ISOLATION_FAILURE": (IncidentClass.RESEARCH, IssueType.IMPLEMENTATION_BUG),
              "PAPER_ONLY_SAFETY_FAILURE": (IncidentClass.EXECUTION, IssueType.IMPLEMENTATION_BUG)}


@dataclass
class AlertConfig:
    """Per-kind switches. Unknown kinds are rejected: there is deliberately no 'MARKET_LOSS' kind, and none can be added by configuration."""
    enabled: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(ALERT_KINDS, True))
    severity: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SEVERITY))

    def __post_init__(self) -> None:
        for d in (self.enabled, self.severity):
            bad = set(d) - set(ALERT_KINDS)
            if bad:
                raise ValueError(f"unknown alert kind(s) {sorted(bad)}; alerts are for operational conditions only")
        for v in self.severity.values():
            Severity(v)

    @classmethod
    def load(cls, path: Path) -> "AlertConfig":
        import json
        if not Path(path).exists():
            return cls()
        d = json.loads(Path(path).read_text())
        return cls(enabled={**dict.fromkeys(ALERT_KINDS, True), **d.get("enabled", {})}, severity={**DEFAULT_SEVERITY, **d.get("severity", {})})


class AlertManager:
    def __init__(self, ops: OpsContext, incidents: IncidentLog | None = None, config: AlertConfig | None = None, notifier: Callable[[dict], None] | None = None) -> None:
        self.ops, self.incidents, self.notifier = ops, incidents, notifier
        self.config = config or AlertConfig.load(ops.root / "prospective" / "alerts_config.json")
        self._store = JsonlStore(ops.root / "prospective" / "alerts.jsonl")

    def raise_alert(self, kind: str, detail: str, session_id: str | None = None, dedupe_key: str | None = None, affected: list | None = None, action: str = "") -> dict | None:
        if kind not in ALERT_KINDS:
            raise ValueError(f"{kind!r} is not an alert kind")
        if not self.config.enabled.get(kind, True):
            return None
        sev = self.config.severity.get(kind, DEFAULT_SEVERITY[kind])
        key = dedupe_key or f"{kind}:{session_id}:{hash_of(detail)[:8]}"
        if any(a["alert_key"] == key for a in self._store.read_all()):
            return None  # the same condition is announced once
        cls, itype = KIND_CLASS[kind]
        inc = None
        if self.incidents is not None:
            inc = self.incidents.open(kind.lower(), cls, itype, Severity(sev), f"{kind}: {detail}", impact=action or "see incident", action_taken=action, session_id=session_id,
                                      affected_records=affected, dedupe_key=hash_of(key)[:12])
        rec = {"alert_key": key, "kind": kind, "severity": sev, "at": pd.Timestamp(self.ops.clock()).isoformat(), "session_id": session_id, "detail": redact(detail, self.ops.env)[:500],
               "incident_id": inc.incident_id if inc else None}
        self._store.append(rec)
        if self.notifier is not None:
            try:
                self.notifier(rec)
            except Exception:  # noqa: BLE001 -- delivery can never disturb the session
                pass
        return rec

    def all(self) -> list[dict]:
        return self._store.read_all()


_ = (canonical_json, Any)
