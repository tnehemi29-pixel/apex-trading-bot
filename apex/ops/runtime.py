"""PaperRuntime: the production entry point of the paper engine (Phase 9).

    start:   verify the ACTIVE frozen manifest (fail closed) -> load configuration -> build the engine WITH the manifest guard
             -> persist the session manifest -> READY -> RUNNING
    cycle:   write-ahead journal (CYCLE_BEGIN + encoded inputs) -> engine.process_cycle under deterministic ids -> invariants
             -> idempotent persistence (all rows stamped with session/version provenance) -> content-hashed engine snapshot
             -> CYCLE_COMMIT
    recover: validate persisted state -> re-verify manifest -> restore newest valid snapshot -> replay every journaled cycle
             after it (deterministic ids => identical rows => idempotent) -> reconcile -> resume

Crash safety argument: the durable state is (snapshot S_k, journal). A crash at ANY point between BEGIN and COMMIT of cycle k+1 leaves
S_k intact; recovery re-executes cycle k+1 from the journaled inputs, producing byte-identical fills/orders/positions, so the
`append_dedup` stores neither duplicate nor lose rows. The engine's internal steps (order creation, fill, position update) are
in-memory and therefore atomic with respect to durable state; the fault points exposed to tests are the durable boundaries.
Paper only: this module imports no broker code and creates no order except inside the simulated engine.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from apex.intraday.entry_store import append_paper_fill, append_paper_order, append_trade_ledger_entry
from apex.intraday.exit_store import append_closed_trade
from apex.intraday.ids import deterministic_ids
from apex.intraday.portfolio_engine import PortfolioCycleResult, PortfolioEngine
from apex.intraday.portfolio_store import append_portfolio_events, append_portfolio_state, append_position_snapshots
from apex.intraday.reconciliation import reconcile_portfolio
from apex.intraday.risk_engine import RiskLimits
from apex.ops import degraded
from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.health import ComponentStatus
from apex.ops.invariants import InvariantViolation, check_all, check_persisted_stores
from apex.ops.manifest_check import ManifestVerificationError, load_and_verify_manifest, verify_active_manifest
from apex.ops.session import (
    CYCLE_STATES, PaperSessionManifest, SessionCorrupt, SessionError, SessionExistsError, SessionState, SessionStore, is_valid_transition,
    read_current_pointer, write_current_pointer,
)
from apex.ops.state_codec import decode, encode
from apex.ops.timeutil import check_cycle_inputs
from apex.research_lab.common import JsonlStore, hash_of, to_plain

S = SessionState


class SimulatedCrash(BaseException):
    """Raised by tests' fault hooks. A BaseException on purpose: the runtime's own error handling must never swallow a 'process death'."""


FAULT_POINTS = ("before_order", "after_order_creation", "after_fill", "after_position_update", "before_portfolio_snapshot", "after_portfolio_snapshot", "during_snapshot",
                "before_commit", "after_commit")


@dataclass
class RuntimeConfig:
    strategy_id: str = "APEX-V1"
    portfolio_id: str = "apex-intraday-v1"
    initial_cash: float = 100_000.0
    risk_limits: RiskLimits | None = None
    data_provider: str = "yfinance"
    bar_frequency: str = "5m"
    max_data_age_seconds: float = 900.0
    heartbeat_interval_seconds: float = 60.0
    snapshot_every_n_cycles: int = 1
    keep_snapshots: int = 3
    reverify_every_n_cycles: int = 12  # re-verify the manifest hourly at 5m bars; 0 = only at start / recover / resume
    period_type: str = "ACTIVE_PAPER"  # set to PROSPECTIVE_PAPER only by the prospective service (real provider, deployed home)
    release_version: str = ""
    deployment_id: str = ""
    require_clean_tree_for_session: bool = False  # activation always requires it (Phase 8/9); a session merely records it unless this is set


@dataclass
class CycleOutcome:
    seq: int
    status: str  # COMMITTED | ABORTED | STORAGE_ERROR
    result: PortfolioCycleResult | None = None
    entries_allowed: bool = True
    blocked_by: list[str] = field(default_factory=list)
    violations: list[InvariantViolation] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "COMMITTED"


class PaperRuntime:
    def __init__(self, ops: OpsContext, config: RuntimeConfig | None = None, fault_hook: Callable[[str], None] | None = None) -> None:
        self.ops = ops
        self.config = config or RuntimeConfig()
        self._fault = fault_hook
        self.engine: PortfolioEngine | None = None
        self.session: PaperSessionManifest | None = None
        self.store: SessionStore | None = None
        self.state: SessionState = S.INITIALIZING
        self.counters: dict[str, Any] = {"last_committed_seq": 0, "last_snapshot_seq": 0, "cycles": 0, "entries": 0, "exits": 0, "rejected": 0, "closed_at": None,
                                         "last_cycle_at": None, "last_market_event": None, "last_signal_event": None, "last_portfolio_update": None,
                                         "pending_manifest_hash": None, "market_state": None, "recovery_count": 0}
        self._last_heartbeat: pd.Timestamp | None = None
        self._data_feed_bad = False
        self._last_equity_value: float | None = None
        self.timings: dict[str, float] = {}  # last cycle's engine / storage wall time (operational metrics only)

    # ================================================================== helpers
    @property
    def stores_dir(self):
        return self.ops.paper_dir / "stores"

    def _hook(self, point: str) -> None:
        if self._fault is not None:
            self._fault(point)

    def _now_iso(self) -> str:
        return pd.Timestamp(self.ops.clock()).isoformat()

    def _audit(self, event_type: AuditEventType, subsystem: str, ids: dict | None = None, detail: Any = "", severity: str = "INFO", once: bool = False) -> None:
        base = {"session_id": self.session.session_id if self.session else None}
        fn = self.ops.audit.record_once if once else self.ops.audit.record
        fn(event_type, subsystem, SYSTEM_VERSION, {**base, **(ids or {})}, detail, severity)

    def _write_state_file(self) -> None:
        assert self.store is not None and self.session is not None
        self.store.write_state({"session_id": self.session.session_id, "state": self.state.value, "manifest": to_plain(self.session), "counters": dict(self.counters),
                                "config": {"initial_cash": self.config.initial_cash, "portfolio_id": self.config.portfolio_id}})

    def _set_state(self, new: SessionState, reason: str = "") -> None:
        if not is_valid_transition(self.state, new):
            raise SessionError(f"illegal session transition {self.state.value} -> {new.value}")
        old, self.state = self.state, new
        if self.store is not None:
            self.store.events.append({"at": self._now_iso(), "from": old.value, "to": new.value, "reason": reason})
            self._write_state_file()
        if old != new:
            self._audit(AuditEventType.SESSION_STATE_CHANGE, "session", {"from": old.value, "to": new.value}, reason)

    def _new_engine(self, manifest) -> PortfolioEngine:
        return PortfolioEngine(portfolio_id=self.config.portfolio_id, initial_cash=self.config.initial_cash, risk_limits=self.config.risk_limits, active_manifest=manifest)

    # ================================================================== start
    def start(self, session_id: str | None = None, carry_over: bool = True, pre_market: bool = False) -> PaperSessionManifest:
        ops = self.ops
        ptr = read_current_pointer(ops.paper_dir)
        prior_engine_blob = None
        if ptr is not None:
            prev = SessionStore(ops.paper_dir, ptr)
            pstate = prev.read_state()  # a corrupt state file raises SessionCorrupt: never silently start over it
            if pstate is not None and pstate["state"] != S.CLOSED.value:
                raise SessionExistsError(f"session {ptr} is unfinished (state {pstate['state']}); use recover() -- a new session must not assume the state is empty")
            if carry_over and pstate is not None and pstate["counters"]["last_snapshot_seq"] >= 0:
                prior_engine_blob = (prev, pstate["counters"]["last_snapshot_seq"])
        # 1. LOAD + VERIFY THE ACTIVE MANIFEST (fail closed; nothing is persisted if this fails)
        manifest = load_and_verify_manifest(ops, self.config.strategy_id, "startup")
        cfg = ops.configs.get(manifest.configuration_version)
        self._audit_start_loads(manifest, cfg)
        rs = ops.repo_state_provider()
        if self.config.require_clean_tree_for_session and not rs.working_tree_clean:
            raise SessionError("working tree is not clean and require_clean_tree_for_session is set")
        sid = session_id or f"SES-{pd.Timestamp(ops.clock()).strftime('%Y%m%dT%H%M%S')}-{hash_of([manifest.manifest_hash(), ptr])[:6]}"
        self.session = PaperSessionManifest(
            session_id=sid, started_at=self._now_iso(), strategy_id=manifest.strategy_id, strategy_version=manifest.strategy_version, model_version=manifest.model_version,
            feature_set_version=manifest.feature_set_version, config_version=manifest.configuration_version, active_manifest_hash=manifest.manifest_hash(),
            code_version=rs.git_commit, working_tree_clean=rs.working_tree_clean, data_provider=self.config.data_provider, bar_frequency=self.config.bar_frequency,
            system_version=SYSTEM_VERSION, uncommitted_file_hash=rs.uncommitted_file_hash, portfolio_id=self.config.portfolio_id, initial_cash=self.config.initial_cash,
            period_type=self.config.period_type, release_version=self.config.release_version, config_hash=cfg.config_hash, deployment_id=self.config.deployment_id,
        )
        self.store = SessionStore(ops.paper_dir, sid)
        self.state = S.INITIALIZING
        self._write_state_file()
        write_current_pointer(ops.paper_dir, sid)
        self.engine = self._new_engine(manifest)
        if prior_engine_blob is not None:
            prev, seq = prior_engine_blob
            try:
                engine_enc, _ = prev.read_snapshot(seq)
                restored = decode(engine_enc)
                restored.manifest_guard = self.engine.manifest_guard  # the NEW session's (verified) manifest governs from here on
                self.engine = restored
                self._audit(AuditEventType.SESSION_RECOVERY, "session", {"carried_over_from": prev.session_id, "snapshot_seq": seq}, "portfolio state carried over from the previous closed session")
            except SessionCorrupt as exc:
                raise SessionError(f"previous session's final snapshot is unusable ({exc}); refusing to start with an assumed-empty portfolio") from exc
        self._start_trading_day()
        self._audit(AuditEventType.SESSION_START, "session", {"active_manifest_hash": self.session.active_manifest_hash}, {"code_version": rs.git_commit, "clean": rs.working_tree_clean})
        self._set_state(S.VALIDATING, "verifying manifest, configuration and carried-over state")
        self._write_snapshot(0)
        self._set_state(S.READY, "manifest verified")
        if pre_market:
            self._set_state(S.PRE_MARKET, "waiting for the market session; no trading yet")
        else:
            self._set_state(S.RUNNING, "started")
        ops.health.report_success("portfolio_engine")
        ops.health.report_success("storage")
        return self.session

    def _start_trading_day(self) -> None:
        """A new session is a new trading day: the tracker's DAY-START equity is the previous close's equity. (Before Phase 10 nothing ever called `start_new_day`, so the
        risk engine's 'daily' loss was really the loss since the engine was created.) A risk halt is NOT cleared here: resuming stays an explicit, audited human act."""
        assert self.engine is not None
        p = self.stores_dir / "portfolio_states.csv"
        last = self.config.initial_cash
        if p.exists():
            eq = pd.read_csv(p, usecols=["equity"])["equity"]
            if len(eq):
                last = float(eq.iloc[-1])
        self.engine.state_tracker.start_new_day(last)
        e = self.engine  # what this session STARTED with (continuity is checked against the previous session's close; the start snapshot itself is pruned during the day)
        self.counters["start_state"] = {"cash": e.ledger.cash, "positions": {k: v for k, v in e.ledger.positions.items() if v}, "order_history": len(e.order_history),
                                        "cumulative_realized_pnl": e.state_tracker._cumulative_realized_pnl, "peak_equity": e.state_tracker._peak_equity,
                                        "day_start_equity": e.state_tracker._day_start_equity, "reservations": sum(1 for r in e.ledger._reservations.values() if r.status.name == "ACTIVE")}

    def begin_market(self, reason: str = "market session open") -> None:
        """PRE_MARKET -> RUNNING. Cycles are refused before this."""
        if self.state != S.PRE_MARKET:
            raise SessionError(f"begin_market is for a PRE_MARKET session, not {self.state.value}")
        self._set_state(S.RUNNING, reason)

    def _audit_start_loads(self, manifest, cfg) -> None:
        self.ops.audit.record(AuditEventType.CONFIGURATION_LOAD, "config", SYSTEM_VERSION, {"config_version": cfg.config_version, "config_hash": cfg.config_hash})
        self.ops.audit.record(AuditEventType.MODEL_LOAD, "model", SYSTEM_VERSION, {"model_version": manifest.model_version, "artifact_hash": manifest.artifact_hash})

    # ================================================================== snapshot / commit
    def _write_snapshot(self, seq: int) -> str:
        assert self.store is not None and self.engine is not None
        enc = encode(self.engine)
        eh = self.store.write_snapshot(seq, enc, mid_write_hook=lambda: self._hook("during_snapshot"))
        self.counters["last_snapshot_seq"] = seq
        self.store.prune_snapshots(self.config.keep_snapshots)
        return eh

    # ================================================================== cycle
    def _require_cycle_state(self) -> None:
        if self.engine is None or self.state not in CYCLE_STATES:
            raise SessionError(f"cycles cannot run in state {self.state.value}")

    def _decide_entries(self, now: pd.Timestamp, market_data: dict) -> tuple[bool, list[str]]:
        h = self.ops.health
        stamps = [s.bar.market_timestamp for s in market_data.values() if getattr(s, "bar", None) is not None]
        newest = max(stamps) if stamps else None
        stale = newest is None or (pd.Timestamp(now) - pd.Timestamp(newest)).total_seconds() > self.config.max_data_age_seconds
        if stale and not self._data_feed_bad:
            h.report_error("data_feed", "market data is stale or missing" + (f" (newest bar {newest})" if newest is not None else ""), ComponentStatus.STALE)
            self._audit(AuditEventType.MARKET_DATA_OUTAGE, "data_feed", {"newest_bar": str(newest)}, "new entries are blocked; exits proceed", "WARNING")
        elif not stale and self._data_feed_bad:
            h.report_success("data_feed")
            self._audit(AuditEventType.MARKET_DATA_RECOVERED, "data_feed", {})
        elif not stale:
            h.report_success("data_feed")
        self._data_feed_bad = stale
        assert self.engine is not None
        try:  # the risk engine gates every entry: if it cannot answer a trivial question, no entry may be attempted
            self.engine.risk_engine.evaluate_exit(None, True)
            h.report_success("risk_engine")
        except Exception as exc:  # noqa: BLE001
            if h.status_of("risk_engine") != ComponentStatus.FAILED:
                self._audit(AuditEventType.SYSTEM_FAILURE, "risk_engine", {}, f"risk engine unavailable ({type(exc).__name__}); new entries blocked, safe exits proceed", "ERROR")
            h.report_error("risk_engine", f"{type(exc).__name__}: {exc}")
        blocked = degraded.entries_blocked_by(h)
        return (not blocked), blocked

    def run_cycle(self, observations: list, market_data: dict, now: pd.Timestamp, market_open: bool = True, force_no_entries: bool = False) -> CycleOutcome:
        self._require_cycle_state()
        assert self.engine is not None and self.store is not None
        check_cycle_inputs(observations, market_data, now)  # tz-aware + causal, or the cycle is refused before anything is journaled
        stop = degraded.must_stop_trading(self.ops.health)
        if stop:
            self._halt(f"components failed: {stop}")
            raise SessionError(f"trading stopped: {stop} not healthy")
        if self.config.reverify_every_n_cycles and self.counters["cycles"] and self.counters["cycles"] % self.config.reverify_every_n_cycles == 0:
            self.check_manifest()
            if self.state == S.HALTED and self.ops.health.status_of("active_manifest") == ComponentStatus.FAILED:
                raise SessionError("active manifest failed re-verification; session halted")
        entries_allowed, blocked = self._decide_entries(now, market_data)
        if force_no_entries:  # the daily close: new entries stop, exits keep running
            entries_allowed = False
        seq = self.counters["last_committed_seq"] + 1
        inputs = {"observations": list(observations), "market_data": dict(market_data), "now": pd.Timestamp(now), "market_open": bool(market_open), "entries_allowed": entries_allowed}
        self.store.begin(seq, pd.Timestamp(now).isoformat(), encode(inputs))
        self._hook("before_order")
        out = self._apply_cycle(seq, inputs, replay=False)
        out.blocked_by = blocked
        if out.ok:
            self._after_commit_state(out, blocked)
        return out

    def _run_engine(self, seq: int, inputs: dict) -> tuple[PortfolioCycleResult, list[InvariantViolation]]:
        """Deterministic engine step shared by live execution and replay (same inputs + same state => identical result and ids)."""
        assert self.engine is not None and self.session is not None
        now = inputs["now"]
        with deterministic_ids(f"{self.session.session_id}|{seq}"):
            result = self.engine.process_cycle(inputs["observations"], inputs["market_data"], now, inputs["market_open"], inputs["entries_allowed"])
        violations = check_all(self.engine, result.portfolio_state, self.config.initial_cash)
        if violations and not self.engine.risk_engine.is_halted:
            self.engine.risk_engine.halt(now, "INVARIANT_VIOLATION")
            result.halted = True
        return result, violations

    def _apply_cycle(self, seq: int, inputs: dict, replay: bool) -> CycleOutcome:
        """Full cycle: engine -> persist -> snapshot -> commit. `replay` marks a recovery re-execution of a cycle that never committed."""
        assert self.engine is not None and self.store is not None and self.session is not None
        now = inputs["now"]
        t0 = time.perf_counter()
        try:
            result, violations = self._run_engine(seq, inputs)
        except Exception as exc:
            return self._abort(seq, f"{type(exc).__name__}: {exc}")
        t1 = time.perf_counter()
        try:
            self._persist(seq, result, now)
            self._audit_cycle_details(seq, result, violations)  # before the commit: on a replay these are deduplicated (record_once)
            self._commit(seq)
        except OSError as exc:
            self.ops.health.report_error("storage", f"{type(exc).__name__}: {exc}")
            self._audit(AuditEventType.SYSTEM_FAILURE, "storage", {"cycle_seq": seq}, f"{type(exc).__name__}", "ERROR")
            self._rebuild_engine()
            self._set_state(S.HALTED, "storage failure; cycle left uncommitted for recovery")
            return CycleOutcome(seq, "STORAGE_ERROR", None, inputs["entries_allowed"], error=str(exc))
        self.timings = {"engine_seconds": t1 - t0, "storage_seconds": time.perf_counter() - t1}
        self.counters["cycles"] += 1
        self.counters["last_cycle_at"] = pd.Timestamp(now).isoformat()
        self.counters["last_portfolio_update"] = pd.Timestamp(result.portfolio_state.timestamp).isoformat()
        stamps = [s.bar.market_timestamp for s in inputs["market_data"].values() if getattr(s, "bar", None) is not None]
        if stamps:
            self.counters["last_market_event"] = max(pd.Timestamp(t) for t in stamps).isoformat()
        if inputs["observations"]:
            self.counters["last_signal_event"] = max(pd.Timestamp(o.evaluation_timestamp) for o in inputs["observations"]).isoformat()
        self.counters["entries"] += sum(1 for r in result.entry_results.values() if r.audit is not None and not r.rejected)
        self.counters["exits"] += sum(1 for r in result.exit_results.values() if r.audit is not None)
        self.counters["rejected"] += sum(1 for r in result.entry_results.values() if r.rejected)
        self._last_equity_value = result.portfolio_state.equity
        self._write_state_file()
        self._audit(AuditEventType.CYCLE_COMMIT, "session", {"cycle_seq": seq}, {"equity": result.portfolio_state.equity}, once=True)
        return CycleOutcome(seq, "COMMITTED", result, inputs["entries_allowed"], violations=violations)

    def _abort(self, seq: int, reason: str) -> CycleOutcome:
        assert self.store is not None
        self.store.abort(seq, reason)
        self.ops.health.report_error("portfolio_engine", reason)
        self._audit(AuditEventType.SYSTEM_FAILURE, "portfolio_engine", {"cycle_seq": seq}, reason, "ERROR")
        self._rebuild_engine()  # the failed cycle may have half-mutated the in-memory engine: restore the last committed state
        self._set_state(S.HALTED, f"cycle {seq} aborted")
        return CycleOutcome(seq, "ABORTED", None, error=reason)

    def _persist(self, seq: int, result: PortfolioCycleResult, now: pd.Timestamp) -> None:
        prov = self.session.provenance() if self.session else None
        sd = self.stores_dir
        sd.mkdir(parents=True, exist_ok=True)
        orders = [r.order for r in result.entry_results.values() if r.order is not None] + [r.order for r in result.exit_results.values() if r.order is not None]
        for o in orders:
            append_paper_order(sd / "paper_orders.csv", o, pd.Timestamp(now), prov)
        self._hook("after_order_creation")
        for o in orders:
            for f in o.fills:
                append_paper_fill(sd / "paper_fills.csv", f, prov)
        self._hook("after_fill")
        for entry in result.entry_results.values():
            if entry.audit is not None and not entry.rejected:
                append_trade_ledger_entry(sd / "trade_ledger.csv", entry.audit, prov)
        for ex in result.exit_results.values():
            if ex.audit is not None:
                append_closed_trade(sd / "closed_trades.csv", ex.audit, prov)
        self._hook("after_position_update")
        append_position_snapshots(sd / "position_snapshots.csv", result.portfolio_state, prov)
        self._hook("before_portfolio_snapshot")
        append_portfolio_state(sd / "portfolio_states.csv", result.portfolio_state, prov)
        self._hook("after_portfolio_snapshot")
        append_portfolio_events(sd / "portfolio_events.csv", result.events, prov)

    def _commit(self, seq: int) -> str:
        assert self.store is not None
        every = max(1, self.config.snapshot_every_n_cycles)
        snap_seq = seq if seq % every == 0 else None
        eh = self._write_snapshot(seq) if snap_seq is not None else hash_of(encode(self.engine))
        self._hook("before_commit")
        self.store.commit(seq, snap_seq, eh)
        self.counters["last_committed_seq"] = seq
        self._hook("after_commit")
        return eh

    def _audit_cycle_details(self, seq: int, result: PortfolioCycleResult, violations: list[InvariantViolation]) -> None:
        for t, r in result.entry_results.items():
            if r.rejected:
                self._audit(AuditEventType.ENTRY_REJECTED, "entry_engine", {"cycle_seq": seq, "ticker": t}, str(r.rejection_reason), once=True)
            elif r.order is not None:
                oid = r.order.order_id
                self._audit(AuditEventType.PAPER_ORDER, "entry_engine", {"cycle_seq": seq, "order_id": oid, "ticker": t, "candidate_id": r.order.candidate_id}, r.order.status.value, once=True)
                for f in r.order.fills:
                    self._audit(AuditEventType.PAPER_FILL, "execution_simulator", {"cycle_seq": seq, "fill_id": f.fill_id, "order_id": oid, "ticker": t}, f"{f.quantity}@{f.price}", once=True)
                self._audit(AuditEventType.POSITION_CHANGE, "portfolio_engine", {"cycle_seq": seq, "ticker": t, "candidate_id": r.order.candidate_id}, "ENTRY", once=True)
        for t, ex in result.exit_results.items():
            if ex.order is not None and ex.audit is not None:
                oid = ex.order.order_id
                self._audit(AuditEventType.PAPER_ORDER, "exit_engine", {"cycle_seq": seq, "order_id": oid, "ticker": t}, ex.order.status.value, once=True)
                for f in ex.order.fills:
                    self._audit(AuditEventType.PAPER_FILL, "execution_simulator", {"cycle_seq": seq, "fill_id": f.fill_id, "order_id": oid, "ticker": t}, f"{f.quantity}@{f.price}", once=True)
                self._audit(AuditEventType.POSITION_CHANGE, "portfolio_engine", {"cycle_seq": seq, "ticker": t, "position_id": ex.audit.position_id}, ex.audit.exit_reason, once=True)
        for e in result.events:
            if e.event_type.value in ("RISK_WARNING", "RISK_BLOCKED"):
                self._audit(AuditEventType.RISK_WARNING, "risk_engine", {"cycle_seq": seq, "event_id": e.event_id, "ticker": e.symbol}, ",".join(e.reason_codes), "WARNING", once=True)
            elif e.event_type.value == "PORTFOLIO_RISK_HALT":
                self._audit(AuditEventType.RISK_HALT, "risk_engine", {"cycle_seq": seq, "event_id": e.event_id}, ",".join(e.reason_codes), "ERROR", once=True)
        for v in violations:
            self._audit(AuditEventType.INVARIANT_VIOLATION, "invariants", {"cycle_seq": seq, "code": v.code}, v.detail, "ERROR", once=True)

    def _after_commit_state(self, out: CycleOutcome, blocked: list[str]) -> None:
        assert out.result is not None
        h = self.ops.health
        h.report_success("portfolio_engine")
        h.report_success("storage")
        self.counters["market_state"] = "OPEN"
        if out.result.halted or out.violations:
            if self.state != S.HALTED:
                self._set_state(S.HALTED, "risk halt" if out.result.halted else "invariant violation")
        elif blocked or degraded.degraded_view(h):
            if self.state == S.RUNNING:
                self._set_state(S.DEGRADED, f"degraded: {blocked or degraded.degraded_view(h)}")
        elif self.state == S.DEGRADED:
            self._set_state(S.RUNNING, "all components healthy")
        self._maybe_heartbeat()
        self._write_state_file()

    # ================================================================== heartbeat
    def _maybe_heartbeat(self, force: bool = False) -> None:
        now = pd.Timestamp(self.ops.clock())
        if not force and self._last_heartbeat is not None and (now - self._last_heartbeat).total_seconds() < self.config.heartbeat_interval_seconds:
            return
        assert self.session is not None
        c = self.counters
        self._last_heartbeat = now
        self.ops.health.heartbeat("portfolio_engine")
        rec = {"session_id": self.session.session_id, "timestamp": now.isoformat(), "market_state": c["market_state"], "portfolio_equity": self._last_equity_value,
               "last_market_event": c["last_market_event"], "last_signal_event": c["last_signal_event"], "last_portfolio_update": c["last_portfolio_update"]}
        JsonlStore(self.ops.paper_dir / "heartbeats.jsonl").append(rec)

    def heartbeat(self) -> None:
        self._maybe_heartbeat(force=True)

    # ================================================================== manifest re-verification
    def check_manifest(self) -> bool:
        """Re-verify the manifest the session started with. A failure HALTS the session. A NEWER activation does not switch models
        mid-session: it is recorded as pending and takes effect only on the next session start."""
        assert self.session is not None
        res = verify_active_manifest(self.ops, self.session.strategy_id)
        if not res.ok:
            self.ops.health.report_error("active_manifest", "; ".join(res.failures)[:500])
            self._audit(AuditEventType.MANIFEST_FAILURE, "active_manifest", {"context": "session"}, {"failed_checks": res.failures}, "ERROR")
            self._halt("active manifest failed re-verification")
            return False
        self.ops.health.report_success("active_manifest")
        assert res.record is not None
        if res.record.manifest_hash != self.session.active_manifest_hash and self.counters["pending_manifest_hash"] != res.record.manifest_hash:
            self.counters["pending_manifest_hash"] = res.record.manifest_hash
            self._audit(AuditEventType.MANIFEST_SUPERSEDED_PENDING_RESTART, "active_manifest", {"pending": res.record.manifest_hash}, "session continues on its start manifest; restart to adopt", "WARNING")
            self._write_state_file()
        return True

    # ================================================================== operator controls
    def _halt(self, reason: str) -> None:
        if self.state not in (S.HALTED, S.CLOSED, S.CLOSING):
            self._set_state(S.HALTED, reason)

    def pause(self, actor: str, reason: str) -> None:
        self._set_state(S.PAUSED, f"{actor}: {reason}")

    def resume(self, actor: str, reason: str) -> None:
        if self.state != S.PAUSED:
            raise SessionError(f"resume is for a PAUSED session, not {self.state.value}")
        self.check_manifest()
        if self.state == S.PAUSED:
            self._set_state(S.RUNNING, f"{actor}: {reason}")

    def resume_from_halt(self, actor: str, reason: str) -> None:
        """Explicit, audited: re-verify the manifest, re-check invariants and reconciliation, then clear the risk halt."""
        assert self.engine is not None
        if self.state != S.HALTED:
            raise SessionError(f"not HALTED (state {self.state.value})")
        self._set_state(S.RECOVERING, f"{actor}: {reason}")
        ok = self.check_manifest_no_halt()
        rec = reconcile_portfolio(self.engine.ledger, self.engine.position_registry, self.engine.order_history, pd.Timestamp(self.ops.clock()))
        if not ok or not rec.ok:
            self._set_state(S.HALTED, "resume refused: manifest or reconciliation failed")
            raise SessionError("resume refused: manifest or reconciliation failed")
        self.engine.risk_engine.resume()
        self._set_state(S.READY, "checks passed")
        self._set_state(S.RUNNING, f"{actor}: {reason}")

    def check_manifest_no_halt(self) -> bool:
        assert self.session is not None
        return verify_active_manifest(self.ops, self.session.strategy_id).ok

    def stop(self, actor: str, reason: str) -> None:
        """Orderly shutdown: CLOSING -> final snapshot -> CLOSED. The next start() carries the portfolio over from this snapshot."""
        assert self.store is not None and self.session is not None
        if self.state == S.CLOSED:
            return
        self._set_state(S.CLOSING, f"{actor}: {reason}")
        self._hook("during_shutdown")
        self._write_snapshot(self.counters["last_committed_seq"])
        self.counters["closed_at"] = self._now_iso()
        self._set_state(S.CLOSED, "closed")
        self._audit(AuditEventType.SESSION_STOP, "session", {"last_committed_seq": self.counters["last_committed_seq"]}, f"{actor}: {reason}")

    # ================================================================== recovery
    def _load_committed_state(self, include_pending: bool) -> tuple[PortfolioEngine, list[dict]]:
        """Restore the newest valid snapshot and re-execute every journaled cycle after it (committed always; pending if requested)."""
        assert self.store is not None and self.session is not None
        engine, snap_seq = None, None
        for seq in reversed(self.store.snapshot_seqs()):
            try:
                enc, _ = self.store.read_snapshot(seq)
                engine, snap_seq = decode(enc), seq
                break
            except SessionCorrupt:
                self._audit(AuditEventType.SESSION_RECOVERY, "session", {"skipped_snapshot": seq}, "snapshot corrupt; falling back to an older one", "WARNING")
        if engine is None or snap_seq is None:
            raise SessionCorrupt(f"session {self.session.session_id}: no valid engine snapshot")
        journal = self.store.journal()
        committed = {r["seq"] for r in journal if r["kind"] == "CYCLE_COMMIT"}
        aborted = {r["seq"] for r in journal if r["kind"] == "CYCLE_ABORT"}
        todo = [r for r in journal if r["kind"] == "CYCLE_BEGIN" and r["seq"] > snap_seq and r["seq"] not in aborted and (r["seq"] in committed or include_pending)]
        return engine, todo

    def _rebuild_engine(self) -> None:
        """Discard the in-memory engine and restore the committed state (snapshot + committed cycles after it)."""
        engine, todo = self._load_committed_state(include_pending=False)
        self.engine = engine
        for rec in todo:
            self._replay_committed(rec)

    def _replay_committed(self, rec: dict) -> None:
        """Engine-only re-execution of a cycle that already committed: its rows are durable, so nothing is written again."""
        self._run_engine(rec["seq"], decode(rec["inputs"]))
        self.counters["last_committed_seq"] = max(self.counters["last_committed_seq"], rec["seq"])

    def _replay_pending(self, rec: dict) -> CycleOutcome:
        """Full re-execution of a cycle that began but never committed: identical ids => identical rows => the dedup'd stores end up complete, never duplicated."""
        return self._apply_cycle(rec["seq"], decode(rec["inputs"]), replay=True)

    def recover(self) -> dict:
        """persisted state -> validate -> reconcile -> resume."""
        ops = self.ops
        sid = read_current_pointer(ops.paper_dir)
        if sid is None:
            raise SessionError("no session to recover")
        self.store = SessionStore(ops.paper_dir, sid)
        persisted = self.store.read_state()
        if persisted is None:
            raise SessionCorrupt(f"session {sid} has no state file")
        if persisted["state"] == S.CLOSED.value:
            raise SessionError(f"session {sid} is CLOSED; use start()")
        m = persisted["manifest"]
        self.session = PaperSessionManifest(**m)
        self.counters = {**self.counters, **persisted["counters"]}
        self.state = S(persisted["state"])
        self.config.initial_cash = m["initial_cash"]
        self.config.portfolio_id = m["portfolio_id"]
        self._set_state(S.RECOVERING, "process restart")
        self._audit(AuditEventType.SESSION_RECOVERY, "session", {"from_state": persisted["state"], "last_committed_seq": persisted["counters"]["last_committed_seq"]}, "recovery started")
        try:
            manifest = load_and_verify_manifest(ops, self.session.strategy_id, "recovery")
        except ManifestVerificationError:
            self._set_state(S.HALTED, "manifest failed verification during recovery")
            raise
        if manifest.manifest_hash() != self.session.active_manifest_hash:
            # The active model was replaced while the session was down. This session belongs to the OLD manifest: resuming it under a
            # different model would silently change behaviour mid-session, so it is refused. Close it and start a new session.
            self._audit(AuditEventType.MANIFEST_FAILURE, "active_manifest", {"context": "recovery", "session_manifest": self.session.active_manifest_hash,
                                                                              "current_manifest": manifest.manifest_hash()}, "manifest changed while the session was down", "ERROR")
            self._set_state(S.HALTED, "active manifest changed while down")
            raise SessionError("the active manifest changed while the session was down; close this session (stop) and start a new one")
        self._set_state(S.VALIDATING, "validating persisted state (snapshots, journal, stores)")
        engine, todo = self._load_committed_state(include_pending=True)
        self.engine = engine
        journal = self.store.journal()
        committed = {r["seq"] for r in journal if r["kind"] == "CYCLE_COMMIT"}
        snap_seq = max(self.store.snapshot_seqs() or [0])
        for r in journal:  # a crash after the snapshot became durable but before its COMMIT marker: the snapshot IS the durable effect of that cycle
            if r["kind"] == "CYCLE_BEGIN" and r["seq"] <= snap_seq and r["seq"] not in committed and r["seq"] not in {x["seq"] for x in journal if x["kind"] == "CYCLE_ABORT"}:
                self.store.commit(r["seq"], snap_seq, hash_of(encode(self.engine)) if r["seq"] == snap_seq else "")
                committed.add(r["seq"])
        self.counters["last_committed_seq"] = max(committed | {0})
        self.counters["cycles"] = len(committed)
        if committed:  # the journal, not the (possibly one cycle behind) state file, says how far the market loop got
            self.counters["last_cycle_at"] = {r["seq"]: r["now"] for r in journal if r["kind"] == "CYCLE_BEGIN"}[max(committed)]
        for seq in sorted(committed):
            self._audit(AuditEventType.CYCLE_COMMIT, "session", {"cycle_seq": seq}, "commit marker ensured by recovery", once=True)
        replayed = []
        for r in todo:
            if r["seq"] in committed:
                self._replay_committed(r)
                replayed.append((r["seq"], "COMMITTED-REPLAYED"))
            else:
                out = self._replay_pending(r)
                replayed.append((r["seq"], out.status))
                if not out.ok:
                    break
        rec = reconcile_portfolio(self.engine.ledger, self.engine.position_registry, self.engine.order_history, pd.Timestamp(ops.clock()))
        assert self.engine is not None
        problems = list(check_persisted_stores(self.stores_dir))
        self.counters["recovery_count"] = self.counters.get("recovery_count", 0) + 1
        if not rec.ok or problems:
            self._audit(AuditEventType.INVARIANT_VIOLATION, "recovery", {"code": "RECOVERY_RECONCILIATION"},
                        {"reconciliation": [i.code for i in rec.issues], "stores": [p.code for p in problems]}, "ERROR")
            self._set_state(S.HALTED, "post-recovery reconciliation failed")
            return {"status": "HALTED", "replayed": replayed, "problems": [p.code for p in problems], "reconciliation": [i.code for i in rec.issues]}
        ops.health.report_success("portfolio_engine")
        ops.health.report_success("storage")
        self._audit(AuditEventType.SYSTEM_RECOVERY, "session", {"replayed": len(replayed)}, "recovered and reconciled")
        self._set_state(S.READY, "recovered and reconciled")
        self._set_state(S.RUNNING, "resumed")
        return {"status": "RUNNING", "replayed": replayed, "problems": [], "reconciliation": []}

    # ================================================================== status
    def status(self) -> dict:
        return {"session_id": self.session.session_id if self.session else None, "state": self.state.value, "counters": dict(self.counters),
                "manifest_hash": self.session.active_manifest_hash if self.session else None}
