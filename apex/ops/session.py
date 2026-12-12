"""Paper-session lifecycle, provenance manifest and durable session storage (Phase 9, sections 13, 17-19).

States: INITIALIZING, VALIDATING, READY, PRE_MARKET, RUNNING, DEGRADED, PAUSED, HALTED, CLOSING, CLOSED, RECOVERING.
Session state is persisted; on restart the runtime does `persisted state -> validate -> reconcile -> resume`
(never "start a new session and assume the state is empty").

Durable layout, per session (`<paper>/sessions/<session_id>/`):
    state.json         current state + counters, wrapped in a content hash (atomic write)
    events.jsonl       state-change events (append-only)
    journal.jsonl      write-ahead journal: CYCLE_BEGIN (with the encoded inputs) / CYCLE_COMMIT / CYCLE_ABORT
    snapshots/         content-hashed engine snapshots (`apex.ops.state_codec`)
`<paper>/current_session.json` points at the session a restart must recover.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from apex.research_lab.common import IntegrityError, JsonlStore, canonical_json, hash_of, to_plain


class SessionState(str, Enum):
    INITIALIZING = "INITIALIZING"
    VALIDATING = "VALIDATING"
    READY = "READY"
    PRE_MARKET = "PRE_MARKET"
    RUNNING = "RUNNING"
    DEGRADED = "DEGRADED"
    PAUSED = "PAUSED"
    HALTED = "HALTED"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    RECOVERING = "RECOVERING"


S = SessionState
_ALLOWED: dict[SessionState, set[SessionState]] = {
    S.INITIALIZING: {S.VALIDATING, S.READY, S.HALTED, S.RECOVERING},
    S.VALIDATING: {S.READY, S.HALTED, S.RECOVERING},
    S.READY: {S.PRE_MARKET, S.RUNNING, S.CLOSING, S.HALTED, S.RECOVERING},
    S.PRE_MARKET: {S.RUNNING, S.PAUSED, S.CLOSING, S.HALTED, S.RECOVERING},
    S.RUNNING: {S.DEGRADED, S.PAUSED, S.HALTED, S.CLOSING, S.RECOVERING},
    S.DEGRADED: {S.RUNNING, S.PAUSED, S.HALTED, S.CLOSING, S.RECOVERING},
    S.PAUSED: {S.RUNNING, S.CLOSING, S.HALTED, S.RECOVERING},
    S.HALTED: {S.RECOVERING, S.CLOSING},
    S.CLOSING: {S.CLOSED, S.RECOVERING},
    S.CLOSED: set(),
    S.RECOVERING: {S.VALIDATING, S.READY, S.HALTED},
}
CYCLE_STATES = (S.RUNNING, S.DEGRADED, S.HALTED)  # states in which cycles may execute (HALTED: entries are blocked by the engine, exits proceed)


class SessionError(RuntimeError):
    pass


class SessionExistsError(SessionError):
    pass


class SessionCorrupt(IntegrityError):
    pass


def is_valid_transition(a: SessionState, b: SessionState) -> bool:
    return a == b or b in _ALLOWED[a]


@dataclass(frozen=True)
class PaperSessionManifest:
    """The provenance anchor for an entire paper-trading session (spec section 18)."""
    session_id: str
    started_at: str
    strategy_id: str
    strategy_version: str
    model_version: str
    feature_set_version: str
    config_version: str
    active_manifest_hash: str
    code_version: str
    working_tree_clean: bool
    data_provider: str
    bar_frequency: str
    system_version: str
    uncommitted_file_hash: str = ""
    portfolio_id: str = ""
    initial_cash: float = 0.0
    session_schema_version: int = 1
    # Phase 11: what KIND of observation this session produces, and exactly which release produced it
    period_type: str = "ACTIVE_PAPER"  # "PROSPECTIVE_PAPER" only inside a prospective deployment with a real provider
    release_version: str = ""
    config_hash: str = ""
    deployment_id: str = ""
    # Phase 17: exactly which Phase 12-16 integrations were enabled/disabled for this session -- SHADOW/OBSERVE-ONLY,
    # never touches a trading decision. Empty string for any session that never attached an integration.
    integration_config_version: str = ""

    def provenance(self) -> dict[str, str]:
        """The columns stamped on every order / fill / position / snapshot AT CREATION."""
        return {"session_id": self.session_id, "strategy_version": self.strategy_version, "model_version": self.model_version, "config_version": self.config_version,
                "system_version": self.system_version, "period_type": self.period_type}


def _atomic_write(path: Path, text: str, hook: Callable[[], None] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if hook is not None:
        hook()  # a crash here leaves only the .tmp file: the previous good file is untouched
    tmp.replace(path)


class SessionStore:
    def __init__(self, paper_dir: Path, session_id: str) -> None:
        self.session_id = session_id
        self.dir = Path(paper_dir) / "sessions" / session_id
        self.events = JsonlStore(self.dir / "events.jsonl")
        self.journal_store = JsonlStore(self.dir / "journal.jsonl")

    # ------------------------------------------------------------------ state
    def write_state(self, state: dict) -> None:
        plain = to_plain(state)
        _atomic_write(self.dir / "state.json", canonical_json({"state": plain, "state_hash": hash_of(plain)}))

    def read_state(self) -> dict | None:
        p = self.dir / "state.json"
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text())
            ok = hash_of(d["state"]) == d["state_hash"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise SessionCorrupt(f"session {self.session_id}: state.json is corrupt ({exc!r})") from exc
        if not ok:
            raise SessionCorrupt(f"session {self.session_id}: state.json failed its hash check")
        return d["state"]

    # ------------------------------------------------------------------ journal (write-ahead)
    def begin(self, seq: int, now: str, inputs_encoded: Any) -> str:
        h = hash_of(inputs_encoded)
        self.journal_store.append({"kind": "CYCLE_BEGIN", "seq": seq, "now": now, "inputs": inputs_encoded, "inputs_hash": h})
        return h

    def commit(self, seq: int, snapshot_seq: int | None, engine_hash: str) -> None:
        self.journal_store.append({"kind": "CYCLE_COMMIT", "seq": seq, "snapshot_seq": snapshot_seq, "engine_hash": engine_hash})

    def abort(self, seq: int, reason: str) -> None:
        self.journal_store.append({"kind": "CYCLE_ABORT", "seq": seq, "reason": reason[:300]})

    def journal(self) -> list[dict]:
        rows = self.journal_store.read_all()
        for r in rows:
            if r["kind"] == "CYCLE_BEGIN" and hash_of(r["inputs"]) != r["inputs_hash"]:
                raise SessionCorrupt(f"session {self.session_id}: journal inputs for cycle {r['seq']} failed their hash check")
        return rows

    def pending_cycles(self) -> list[dict]:
        """BEGIN records that have neither COMMIT nor ABORT (in order): what a crash left unfinished."""
        rows = self.journal()
        done = {r["seq"] for r in rows if r["kind"] in ("CYCLE_COMMIT", "CYCLE_ABORT")}
        return [r for r in rows if r["kind"] == "CYCLE_BEGIN" and r["seq"] not in done]

    # ------------------------------------------------------------------ snapshots
    def _snap_path(self, seq: int) -> Path:
        return self.dir / "snapshots" / f"snap_{seq:08d}.json"

    def write_snapshot(self, seq: int, engine_encoded: Any, mid_write_hook: Callable[[], None] | None = None) -> str:
        eh = hash_of(engine_encoded)
        _atomic_write(self._snap_path(seq), canonical_json({"seq": seq, "engine": engine_encoded, "engine_hash": eh}), mid_write_hook)
        return eh

    def read_snapshot(self, seq: int) -> tuple[Any, str]:
        p = self._snap_path(seq)
        try:
            d = json.loads(p.read_text())
            ok = hash_of(d["engine"]) == d["engine_hash"] and d["seq"] == seq
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise SessionCorrupt(f"snapshot {seq} is unreadable ({type(exc).__name__})") from exc
        if not ok:
            raise SessionCorrupt(f"snapshot {seq} failed its hash check")
        return d["engine"], d["engine_hash"]

    def snapshot_seqs(self) -> list[int]:
        d = self.dir / "snapshots"
        return sorted(int(p.stem.split("_")[1]) for p in d.glob("snap_*.json")) if d.exists() else []

    def prune_snapshots(self, keep: int) -> None:
        seqs = self.snapshot_seqs()
        for s in seqs[:-keep] if keep > 0 else []:
            self._snap_path(s).unlink(missing_ok=True)


def write_current_pointer(paper_dir: Path, session_id: str) -> None:
    _atomic_write(Path(paper_dir) / "current_session.json", canonical_json({"session_id": session_id}))


def read_current_pointer(paper_dir: Path) -> str | None:
    p = Path(paper_dir) / "current_session.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())["session_id"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise SessionCorrupt(f"current_session.json is corrupt ({exc!r})") from exc
