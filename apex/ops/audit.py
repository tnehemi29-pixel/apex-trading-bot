"""Centralized, append-only, hash-chained operational audit log (Phase 9, section 20).

Every record: seq, timestamp, event_type, subsystem, version, ids (session / order / fill / experiment ...),
detail, severity, prev_hash, hash. Records are redacted (no secrets) before they are written and
each one commits to the previous record's hash, so an edit or deletion breaks `verify_chain()`.
This is an AUDIT mechanism (tamper evidence), not cryptographic identity authentication.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from apex.ops.secrets import redact
from apex.research_lab.common import Clock, IntegrityError, JsonlStore, hash_of, to_plain, utc_now

GENESIS = "0" * 64


class AuditEventType(str, Enum):
    SESSION_START = "SESSION_START"
    SESSION_STOP = "SESSION_STOP"
    SESSION_STATE_CHANGE = "SESSION_STATE_CHANGE"
    SESSION_RECOVERY = "SESSION_RECOVERY"
    MANIFEST_LOAD = "MANIFEST_LOAD"
    MANIFEST_FAILURE = "MANIFEST_FAILURE"
    MANIFEST_SUPERSEDED_PENDING_RESTART = "MANIFEST_SUPERSEDED_PENDING_RESTART"
    CONFIGURATION_LOAD = "CONFIGURATION_LOAD"
    MODEL_LOAD = "MODEL_LOAD"
    MARKET_DATA_OUTAGE = "MARKET_DATA_OUTAGE"
    MARKET_DATA_RECOVERED = "MARKET_DATA_RECOVERED"
    RISK_HALT = "RISK_HALT"
    RISK_WARNING = "RISK_WARNING"
    PAPER_ORDER = "PAPER_ORDER"
    PAPER_FILL = "PAPER_FILL"
    POSITION_CHANGE = "POSITION_CHANGE"
    ENTRY_REJECTED = "ENTRY_REJECTED"
    INVARIANT_VIOLATION = "INVARIANT_VIOLATION"
    RESEARCH_TASK = "RESEARCH_TASK"
    EXPERIMENT_COMPLETED = "EXPERIMENT_COMPLETED"
    EXPERIMENT_FAILED = "EXPERIMENT_FAILED"
    MODEL_VALIDATION = "MODEL_VALIDATION"
    SHADOW_UPDATE = "SHADOW_UPDATE"
    PROMOTION_REQUEST = "PROMOTION_REQUEST"
    PROMOTION_APPROVAL = "PROMOTION_APPROVAL"
    ROLLBACK = "ROLLBACK"
    BASELINE_REGISTERED = "BASELINE_REGISTERED"
    BASE44_SYNC = "BASE44_SYNC"
    SYSTEM_FAILURE = "SYSTEM_FAILURE"
    SYSTEM_RECOVERY = "SYSTEM_RECOVERY"
    WORKER_EVENT = "WORKER_EVENT"
    HEARTBEAT = "HEARTBEAT"
    CYCLE_COMMIT = "CYCLE_COMMIT"
    # Phase 10
    STARTUP_BLOCKED = "STARTUP_BLOCKED"
    DATA_QUALITY = "DATA_QUALITY"
    DAILY_CLOSE = "DAILY_CLOSE"
    EVIDENCE_PACKAGE = "EVIDENCE_PACKAGE"
    FAULT_INJECTED = "FAULT_INJECTED"
    RELEASE_CHECK = "RELEASE_CHECK"
    # Phase 11
    DEPLOYMENT = "DEPLOYMENT"
    ALERT = "ALERT"


class OperationalAuditLog:
    """Append-only, hash-chained. Appends are O(1): the tail (seq, hash) and the `record_once` index are maintained incrementally by reading only the bytes
    appended since the last look (so another process's appends are seen too), instead of re-parsing the whole file on every record. `read` and
    `verify_chain` still scan the whole file -- they are audit operations, not on the trading path."""

    def __init__(self, path: Path, clock: Clock = utc_now, env: Mapping[str, str] | None = None) -> None:
        self._store = JsonlStore(path)
        self._clock = clock
        self._env = env
        self._pos = 0
        self._seq = 0
        self._last = GENESIS
        self._keys: set[tuple[str, str]] = set()

    def _refresh(self) -> None:
        p = self._store.path
        if not p.exists():
            self._pos, self._seq, self._last, self._keys = 0, 0, GENESIS, set()
            return
        if p.stat().st_size < self._pos:  # the file was replaced / truncated: rebuild from scratch
            self._pos, self._seq, self._last, self._keys = 0, 0, GENESIS, set()
        with open(p, "rb") as f:
            f.seek(self._pos)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # only complete lines; a torn tail is not a record yet
        for line in chunk[:end].splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                raise IntegrityError("operational audit log has a corrupt record that is not the tail") from None
            self._seq, self._last = r["seq"], r["hash"]
            self._keys.add((r["event_type"], hash_of(r["ids"])))
        self._pos += end

    def _tail(self) -> tuple[int, str]:
        self._refresh()
        return self._seq, self._last

    def record(self, event_type: AuditEventType, subsystem: str, version: str = "", ids: Mapping[str, Any] | None = None, detail: Any = "",
               severity: str = "INFO") -> dict:
        seq, prev = self._tail()
        body = {
            "seq": seq + 1, "timestamp": pd.Timestamp(self._clock()).isoformat(), "event_type": event_type.value, "subsystem": subsystem, "version": version,
            "ids": redact(to_plain(dict(ids or {})), self._env), "detail": redact(to_plain(detail), self._env), "severity": severity, "prev_hash": prev,
        }
        rec = {**body, "hash": hash_of(body)}
        self._store.append(rec)
        return rec

    def record_once(self, event_type: AuditEventType, subsystem: str, version: str = "", ids: Mapping[str, Any] | None = None, detail: Any = "",
                    severity: str = "INFO") -> dict | None:
        """Idempotent variant for events that a crash-recovery replay may try to write twice: skips if a record with the same
        event type and ids already exists."""
        want = redact(to_plain(dict(ids or {})), self._env)
        self._refresh()
        if (event_type.value, hash_of(want)) in self._keys:
            return None
        return self.record(event_type, subsystem, version, ids, detail, severity)

    def read(self, event_type: AuditEventType | None = None, subsystem: str | None = None) -> list[dict]:
        return [r for r in self._store.read_all() if (event_type is None or r["event_type"] == event_type.value) and (subsystem is None or r["subsystem"] == subsystem)]

    def verify_chain(self) -> bool:
        prev = GENESIS
        for i, r in enumerate(self._store.read_all()):
            body = {k: v for k, v in r.items() if k != "hash"}
            if r["seq"] != i + 1 or body["prev_hash"] != prev or hash_of(body) != r["hash"]:
                raise IntegrityError(f"operational audit log tampered at record {i + 1}")
            prev = r["hash"]
        return True
