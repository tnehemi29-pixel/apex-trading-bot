"""The official APEX paper-system loop (Phase 10, sections 2-6, 13-14, 16).

    startup gate -> (recover | start) -> PRE_MARKET -> per market update:
        receive -> validate -> timestamp -> features/regime/signals -> exits -> entries -> risk -> simulate -> reconcile -> mark -> persist -> emit
    -> daily close (stop entries, exits, final mark, reconcile, cash, snapshot, performance, attribution, report, sync) -> CLOSED

`PaperSystem` owns no trading logic: signals come from a `SignalSource` built from the ACTIVE artifact, decisions and execution stay in `PaperRuntime` /
`PortfolioEngine`, and the loop only sequences, validates and records. Paper only: there is no broker object anywhere in this module or its imports.
"""

from __future__ import annotations

import fcntl
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import pandas as pd

from apex.intraday.bar import BarInterval
from apex.ops import daily_close as DC
from apex.ops.audit import AuditEventType
from apex.ops.context import SYSTEM_VERSION, OpsContext
from apex.ops.daily_summary import build_daily_operational_summary
from apex.ops.evidence import build_package
from apex.ops.feed import EXCLUDING, FeedIssue, ValidatedFeed
from apex.ops.manifest_check import verify_active_manifest
from apex.ops.metrics import AvailabilityTracker, OperationalMetrics
from apex.ops.research_invariants import check_research_integrity
from apex.ops.runtime import PaperRuntime, RuntimeConfig
from apex.ops.session import S, SessionCorrupt, SessionError, SessionStore, read_current_pointer
from apex.ops.signals import SignalSource
from apex.ops.startup import StartupBlocked, StartupReport, enforce_startup_gate, run_startup_gate
from apex.ops.sync import DailySync
from apex.ops.timeutil import cycle_input_problems, require_aware, session_bounds
from apex.research_lab.common import GovernanceError, hash_of, to_plain


@dataclass
class SystemConfig:
    tickers: tuple[str, ...] | None = None  # default: the ACTIVE strategy's universe (configuration-driven, never hard-coded here)
    interval: BarInterval = BarInterval.FIVE_MINUTES
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    stop_entries_last_cycles: int = 1  # the final cycle(s) of a session run with new entries stopped: this IS the daily close's "stop entries, process exits"
    tolerance: float = DC.TOL
    benchmark_names: tuple[str, ...] = ("SPY",)


@dataclass(frozen=True)
class SessionPlan:
    date: str  # market-local trading date
    cycle_times: tuple[pd.Timestamp, ...]  # tz-aware UTC instants, strictly increasing; the last one is the closing cycle


def regular_session_plan(date: str, interval: BarInterval = BarInterval.FIVE_MINUTES) -> SessionPlan:
    b = session_bounds(date)
    if b is None:
        raise GovernanceError(f"{date} is not a trading day")
    step = pd.Timedelta(interval.timedelta)
    times, t = [], b[0] + step
    while t <= b[1]:
        times.append(t)
        t += step
    return SessionPlan(date, tuple(times))


def remaining_plan(plan: SessionPlan, now: pd.Timestamp) -> SessionPlan:
    """Real-time start: only cycles that have not happened yet (a provider cannot be asked for the bar of a past instant as if it were current). Empty after the close."""
    now = require_aware(now, "now")
    return SessionPlan(plan.date, tuple(t for t in plan.cycle_times if t >= now))


@dataclass
class SessionReport:
    session_id: str | None
    date: str
    status: str  # CLOSED | FAILED | HALTED | STARTUP_BLOCKED | ALREADY_CLOSED | RECOVERY_REFUSED
    startup: StartupReport | None = None
    cycles_run: int = 0
    recovered: bool = False
    close: DC.CloseReport | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("CLOSED", "ALREADY_CLOSED")


@dataclass
class RunReport:
    sessions: list[SessionReport] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.sessions) and all(s.ok for s in self.sessions)


SignalFactory = Callable[[Any], SignalSource]


#: halts caused by the RISK LIMITS themselves. The session keeps running in exits-only mode (Phase 6: exits stay available while entries are halted) and closes
#: normally; the halt itself persists until an operator explicitly resumes it. Integrity halts (reconciliation / invariants) are never treated this way.
RISK_LIMIT_HALTS = ("MAX_DAILY_LOSS", "MAX_PORTFOLIO_DRAWDOWN")


def risk_limit_halt(rt: "PaperRuntime") -> bool:
    eng = rt.engine
    halt = eng.risk_engine.active_halt if eng is not None else None
    return rt.state == S.HALTED and halt is not None and halt.halt_reason in RISK_LIMIT_HALTS


class PaperSystem:
    def __init__(self, ops: OpsContext, config: SystemConfig, feed: ValidatedFeed, signal_factory: SignalFactory, sinks: dict[str, Any] | Any | None = None,
                 fault_hook: Callable[[str], None] | None = None, metrics: OperationalMetrics | None = None, benchmarks: Callable[[str], dict[str, pd.Series]] | None = None,
                 prospective: Any = None, integration: Any = None) -> None:
        self.ops, self.config, self.feed, self.signal_factory = ops, config, feed, signal_factory
        self.fault_hook = fault_hook
        self.metrics = metrics or OperationalMetrics()
        self.sync = DailySync(ops, sinks, metrics=self.metrics)
        self.benchmarks = benchmarks
        self.prospective = prospective  # Phase 11: a ProspectiveService when this home is a prospective deployment (None otherwise)
        self.integration = integration  # Phase 17: a Phase17Integration in SHADOW/OBSERVE-ONLY mode (None otherwise; zero code-path change when None)
        self._plan: SessionPlan | None = None
        self._last_backfill: dict[str, int] = {}
        self.probe_now: Callable[[], pd.Timestamp] | None = None  # real-time: probe the provider at the wall clock, not at a future cycle instant
        self.availability = AvailabilityTracker()
        self._open_issues: dict[str, str] = {}
        self._seen_events: deque = deque(maxlen=256)  # bounded: duplicate-event guard
        self.rt: PaperRuntime | None = None
        self.source: SignalSource | None = None
        self.wait_until: Callable[[pd.Timestamp], None] | None = None  # real-time operation: block until the cycle instant (never set in simulations)

    # ------------------------------------------------------------------ helpers
    def _hook(self, point: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(point)

    def _audit(self, et: AuditEventType, sub: str, ids: dict, detail: Any = "", severity: str = "INFO") -> None:
        self.ops.audit.record(et, sub, SYSTEM_VERSION, ids, detail, severity)

    def _tickers(self, source: SignalSource | None) -> list[str]:
        if self.config.tickers is not None:
            return list(self.config.tickers)
        return list(source.universe) if source is not None else []

    # ------------------------------------------------------------------ startup
    def startup_check(self, now: pd.Timestamp | None = None, plan_date: str | None = None) -> tuple[StartupReport, SignalSource | None]:
        ver = verify_active_manifest(self.ops, self.config.runtime.strategy_id)
        source, err = None, None
        if ver.ok and ver.manifest is not None:
            try:
                source = self.signal_factory(ver.manifest)
            except Exception as exc:  # noqa: BLE001 -- a source that cannot be built from the ACTIVE artifact fails the gate; nothing else is substituted
                err = f"signal source could not be built from the active artifact: {type(exc).__name__}: {exc}"[:240]
        extra = None
        if self.prospective is not None:
            probe_t = pd.Timestamp(self.ops.clock()) if now is None else pd.Timestamp(now)
            extra = self.prospective.gate_checks(plan_date or probe_t.tz_convert("America/New_York").strftime("%Y-%m-%d"), pd.Timestamp(self.ops.clock()), self.config.runtime.data_provider)
        rep = run_startup_gate(self.ops, self.config.runtime, self._tickers(source), self.feed, source, now, err, extra)
        return rep, source

    # ------------------------------------------------------------------ one session
    def run_session(self, plan: SessionPlan, resume_halt: tuple[str, str] | None = None) -> SessionReport:
        """Acquires an exclusive, OS-level lock on this session before any processing begins (released
        automatically when this process exits, even on a crash, since flock locks do not survive process death --
        no stale-lock cleanup is needed). Without this, two processes (e.g., a manually-started run racing an
        already-scheduled one) can each commit their own version of the same cycle number from independently
        fetched market data -- found in production: a position recorded as closed twice, each exit computed from
        a slightly different signal fetch, since the downstream dedup key is not robust to genuine concurrent
        writers. A second process is refused outright rather than silently racing the first."""
        sid = f"SES-{plan.date.replace('-', '')}"
        lock_dir = self.ops.paper_dir / "locks"  # NEVER apex_dir/"sessions"/sid: that path's mere existence is how the
        lock_dir.mkdir(parents=True, exist_ok=True)  # recovery logic below detects "a session for this date already started"
        lock_file = open(lock_dir / f"{sid}.lock", "w")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_file.close()
            return SessionReport(sid, plan.date, "STARTUP_BLOCKED", detail=f"session {sid} is already being processed by another process")
        try:
            return self._run_session_locked(plan, resume_halt)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()

    def _run_session_locked(self, plan: SessionPlan, resume_halt: tuple[str, str] | None = None) -> SessionReport:
        ops, cfg = self.ops, self.config
        sid = f"SES-{plan.date.replace('-', '')}"
        self.metrics.start()
        ptr = read_current_pointer(ops.paper_dir)
        if (ops.paper_dir / "sessions" / sid).exists():  # a trading date has exactly one session: an existing one is never overwritten
            try:
                st = SessionStore(ops.paper_dir, sid).read_state()
            except SessionCorrupt as exc:
                return SessionReport(sid, plan.date, "STARTUP_BLOCKED", detail=f"session {sid} state is unreadable: {exc}"[:240])
            if st is not None and st["state"] == S.CLOSED.value:
                if self.prospective is not None:  # a crash between CLOSED and the finalization must not leave the evidence unfinalized
                    try:
                        from apex.ops.evidence import evidence_dir, finalize_package
                        finalize_package(ops, evidence_dir(ops, sid))
                    except Exception:  # noqa: BLE001
                        pass
                return SessionReport(sid, plan.date, "ALREADY_CLOSED", detail="this trading date was already closed")
            if ptr != sid:
                return SessionReport(sid, plan.date, "RECOVERY_REFUSED", detail=f"session {sid} exists in state {st['state'] if st else '?'} but is not the current session")
        self._plan = plan
        first_probe = self.probe_now() if self.probe_now is not None else (plan.cycle_times[0] if plan.cycle_times else None)
        report, source = self.startup_check(first_probe, plan.date)
        try:
            enforce_startup_gate(ops, report)
        except StartupBlocked:
            if self.prospective is not None:
                self.prospective.on_startup_blocked(report, plan.date)
            return SessionReport(None, plan.date, "STARTUP_BLOCKED", startup=report, detail=", ".join(report.reason_codes))
        assert source is not None
        self.source = source
        self._hook("startup")
        rt = PaperRuntime(ops, cfg.runtime, self.fault_hook)
        self.rt = rt
        recovered = False
        try:
            if report.recovery_required:
                info = SessionStore(ops.paper_dir, read_current_pointer(ops.paper_dir) or "").read_state() or {}
                if (info.get("counters") or {}).get("session_date") != plan.date:
                    return SessionReport(read_current_pointer(ops.paper_dir), plan.date, "RECOVERY_REFUSED", startup=report,
                                         detail="an unfinished session from another date exists; recover and close it before starting a new trading date")
                res = rt.recover()
                recovered = True
                self.metrics.incr("recoveries")
                replayed_pending = sum(1 for _, status in res["replayed"] if status == "COMMITTED")  # cycles that began, never committed, and were completed by recovery
                self.metrics.incr("cycles", replayed_pending)
                self.metrics.incr("snapshots", replayed_pending)
                if res["status"] != "RUNNING":
                    return SessionReport(rt.session.session_id if rt.session else None, plan.date, "HALTED", startup=report, recovered=True, detail="post-recovery reconciliation failed")
                sid = rt.session.session_id  # type: ignore[union-attr]
            else:
                rt.start(sid, pre_market=True)
                if self.integration is not None and rt.session is not None:  # Phase 17: recorded provenance only -- section 46 -- never a behavior change
                    import dataclasses as _dc
                    rt.session = _dc.replace(rt.session, integration_config_version=self.integration.config.config_version())
                rt.counters["session_date"] = plan.date
                rt._write_state_file()
                self.metrics.incr("sessions")
        except (SessionError, GovernanceError) as exc:
            return SessionReport(sid, plan.date, "RECOVERY_REFUSED" if report.recovery_required else "STARTUP_BLOCKED", startup=report, detail=str(exc)[:240])

        if resume_halt is not None and rt.engine is not None and rt.engine.risk_engine.is_halted:  # explicit, audited human act (Phase 6: never automatic)
            self._audit(AuditEventType.RISK_HALT, "risk_engine", {"session_id": sid, "action": "RESUMED", "halt": rt.engine.risk_engine.active_halt.halt_reason},  # type: ignore[union-attr]
                        f"{resume_halt[0]}: {resume_halt[1]}", "WARNING")
            rt.engine.risk_engine.resume()
        done = pd.Timestamp(rt.counters["last_cycle_at"]) if rt.counters.get("last_cycle_at") else None
        n = len(plan.cycle_times)
        ran = 0
        step = pd.Timedelta(cfg.interval.timedelta)
        for i, t in enumerate(plan.cycle_times):
            t = require_aware(t, "cycle time")
            if done is not None and t <= done:
                continue  # already committed before the interruption: resume from the correct market state
            if rt.state == S.PRE_MARKET:
                rt.begin_market()
            if rt.state == S.HALTED and not risk_limit_halt(rt):
                break
            closing = i >= n - cfg.stop_entries_last_cycles
            out = self._one_cycle(rt, source, t, closing, step)
            if out is None or not out.ok:
                self.metrics.incr("errors")
                if self.prospective is not None:
                    self.prospective.on_halt(self, rt, plan, (out.error if out else "cycle raised") or "cycle failed", "HALTED")
                return SessionReport(sid, plan.date, "HALTED", startup=report, cycles_run=ran, recovered=recovered, detail=(out.error if out else "cycle raised") or "cycle failed")
            ran += 1
        if rt.state == S.HALTED and not risk_limit_halt(rt):
            if self.prospective is not None:
                self.prospective.on_halt(self, rt, plan, "session halted during the loop", "HALTED")
            return SessionReport(sid, plan.date, "HALTED", startup=report, cycles_run=ran, recovered=recovered, detail="session halted during the loop")
        close = self._daily_close(rt, plan)
        return SessionReport(sid, plan.date, close.status, startup=report, cycles_run=ran, recovered=recovered, close=close)

    # ------------------------------------------------------------------ one market update
    def _one_cycle(self, rt: PaperRuntime, source: SignalSource, t: pd.Timestamp, closing: bool, step: pd.Timedelta):
        m, ops = self.metrics, self.ops
        if self.wait_until is not None:
            self.wait_until(t)
        with m.timer("cycle"):
            with m.timer("data"):
                fr = self.feed.poll(self._tickers(source), t)
            self._hook("after_market_data")
            self._last_backfill = fr.backfilled
            self._record_feed_issues(fr.issues, fr.recovered, t)
            slices = dict(fr.slices)
            passthrough = False
            if not slices and not fr.excluded and fr.unchanged:
                newest = max(s.bar.market_timestamp for s in fr.unchanged.values() if s.bar is not None)
                if (t - newest).total_seconds() <= self.feed.max_age_seconds:
                    m.incr("skipped_duplicates")
                    return _NoopOutcome()  # a repeated market event and nothing else: idempotent no-op
                slices = dict(fr.unchanged)  # the feed has gone quiet: hand the runtime the last (now stale) data so it degrades and blocks entries
                passthrough = True
            # tz-aware + causal inputs only: an asset whose data would let a stage see the future is dropped for this cycle, never repaired
            for tk in list(slices):
                bad = cycle_input_problems([], {tk: slices[tk]}, t)
                if bad:
                    self._audit(AuditEventType.DATA_QUALITY, "time_integrity", {"ticker": tk, "session_id": rt.session.session_id if rt.session else None}, bad[:2], "WARNING")
                    del slices[tk]
            key = hash_of(sorted((tk, str(s.bar.market_timestamp)) for tk, s in slices.items() if s.bar is not None))
            if slices and key in self._seen_events and not closing and not passthrough:
                m.incr("skipped_duplicates")
                return _NoopOutcome()  # the same market event again: nothing new to decide (idempotent)
            self._seen_events.append(key)
            for s in slices.values():
                if s.bar is not None:
                    m.observe("data_age", (t - s.bar.market_timestamp).total_seconds())
            obs: list = []
            decision_ok = True
            with m.timer("decision"):
                try:
                    obs = source.observations(t, slices)
                    ops.health.report_success("signal_engine")
                except Exception as exc:  # noqa: BLE001
                    decision_ok = False
                    ops.health.report_error("signal_engine", f"{type(exc).__name__}: {exc}")
                    self._audit(AuditEventType.SYSTEM_FAILURE, "signal_engine", {"session_id": rt.session.session_id if rt.session else None}, f"{type(exc).__name__}", "ERROR")
            self._hook("after_signal_creation")
            open_ = True
            try:
                out = rt.run_cycle(obs, slices, t, market_open=open_, force_no_entries=closing)
            except SessionError as exc:  # the runtime refused the cycle (a critical component failed / the manifest no longer verifies): the session is HALTED
                return _RefusedOutcome(str(exc))
            m.observe("execution", rt.timings.get("engine_seconds", 0.0))
            m.observe("storage", rt.timings.get("storage_seconds", 0.0))
        if out.ok:
            m.incr("cycles")
            m.incr("events_processed", len(slices) + len(obs))
            m.incr("snapshots")
            if out.result is not None:
                m.incr("orders", sum(1 for r in list(out.result.entry_results.values()) + list(out.result.exit_results.values()) if r.order is not None))
        if self.integration is not None and out.ok:  # Phase 17: SHADOW/OBSERVE-ONLY -- read-only over `out`/`rt`; never influences the outcome already decided above
            self.integration.on_cycle(rt, t, obs, slices, out)
        self._availability(rt, out, bool(slices), decision_ok, step)
        return out

    def _record_feed_issues(self, issues: list[FeedIssue], recovered: list[str], t: pd.Timestamp) -> None:
        sid = self.rt.session.session_id if self.rt and self.rt.session else None
        now_bad = {i.ticker: i.code.value for i in issues if i.code in EXCLUDING}
        for i in issues:
            self.metrics.incr("data_issues")
            if self._open_issues.get(i.ticker) != i.code.value or i.code not in EXCLUDING:
                self._audit(AuditEventType.DATA_QUALITY, "feed", {"ticker": i.ticker, "code": i.code.value, "session_id": sid, "cycle_time": str(t)}, i.detail,
                            "WARNING" if i.code in EXCLUDING else "INFO")
        for tk, n in (self._last_backfill or {}).items():
            self._audit(AuditEventType.DATA_QUALITY, "feed", {"ticker": tk, "code": "BACKFILL", "session_id": sid, "cycle_time": str(t)}, f"{n} missing bar(s) backfilled and validated for continuity")
        for tk in recovered:
            self._audit(AuditEventType.MARKET_DATA_RECOVERED, "feed", {"ticker": tk, "session_id": sid, "cycle_time": str(t)}, "usable data returned for this asset")
        self._open_issues = {tk: c for tk, c in {**self._open_issues, **now_bad}.items() if tk not in recovered and (tk in now_bad)}

    def _availability(self, rt: PaperRuntime, out: Any, data_ok: bool, decision_ok: bool, step: pd.Timedelta) -> None:
        h = self.ops.health

        def comp(name: str) -> bool | None:
            s = h.status_of(name).value
            if s == "DISABLED" or (name == "research_worker" and h.component(name).last_heartbeat is None):
                return None  # not running by design (never started / shut down): not applicable, not 'down'
            return s == "HEALTHY"
        storage_ok = getattr(out, "status", "COMMITTED") != "STORAGE_ERROR"
        self.availability.record_market_interval(step.total_seconds(), {
            "data": data_ok, "decision": decision_ok, "paper_execution": bool(getattr(out, "ok", True)), "storage": storage_ok,
            "research_worker": comp("research_worker"), "base44": comp("base44_sync") if self.sync.configured else None})

    # ------------------------------------------------------------------ daily close (section 13)
    def _daily_close(self, rt: PaperRuntime, plan: SessionPlan) -> DC.CloseReport:
        ops, cfg = self.ops, self.config
        sid = rt.session.session_id  # type: ignore[union-attr]
        rep = DC.CloseReport(sid, plan.date, "FAILED")

        def step(name: str, ok: bool, detail: str = "", warn: bool = False) -> bool:
            rep.steps.append((name, "OK" if ok else ("WARN" if warn else "FAILED"), detail))
            return ok
        step("stop_new_entries", True, f"final {cfg.stop_entries_last_cycles} cycle(s) ran with entries stopped")
        step("process_supported_exits", True, "exits evaluated under the frozen exit logic in the closing cycle")
        step("final_mark_to_market", rt.counters.get("last_cycle_at") is not None, "positions marked at the closing cycle's validated prices")
        problems = DC.structural_reconciliation(rt)
        step("reconcile_orders_fills_positions", not problems, "; ".join(problems[:3]))
        self._hook("during_performance")
        try:
            bench = self.benchmarks(plan.date) if self.benchmarks else {}
            result = DC.compute_performance(rt.stores_dir, rt.config.portfolio_id, rt.config.initial_cash, rt.session.config_version, rt.session.system_version, bench)  # type: ignore[union-attr]
            step("performance_and_attribution", True, f"{len(result.metrics)} metrics, {len(result.attribution)} attribution dimensions")
        except Exception as exc:  # noqa: BLE001
            step("performance_and_attribution", False, f"{type(exc).__name__}: {exc}"[:200])
            self._fail(rt, rep, "performance calculation failed")
            return rep
        acct = DC.reconcile_accounting(rt.engine, result, rt.stores_dir, rt.config.initial_cash, cfg.tolerance)
        rep.accounting, rep.performance = acct, result
        step("reconcile_cash_and_equity", acct.ok, "; ".join(acct.failures[:3]))
        daily, text = DC.daily_report_bundle(result, plan.date, rt.session.data_provider)  # type: ignore[union-attr]
        rep.daily_report, rep.daily_report_text = daily, text
        step("daily_report", bool(daily.get("available")), "" if daily.get("available") else str(daily.get("note")))
        violations = [f"{v.code}: {v.detail}" for v in check_research_integrity(ops)]  # research invariants are re-checked at every close; they never block paper, but they are surfaced
        step("research_integrity", not violations, "; ".join(violations[:2]), warn=True)
        summary = build_daily_operational_summary(ops, plan.date, daily, rt.session.strategy_id, sid)  # type: ignore[union-attr]
        if problems or not acct.ok:
            self._fail(rt, rep, "; ".join((problems + acct.failures)[:3]))
            self._package(rt, rep, result, acct, daily, text, summary, violations, self._extras(rt, plan, result, acct, daily, problems, rep))  # a failed session is evidence too
            return rep
        self._package(rt, rep, result, acct, daily, text, summary, violations, self._extras(rt, plan, result, acct, daily, problems, rep))
        self._hook("during_base44_sync")
        try:
            rep.sync = self.sync.sync_session(rt, result, daily, text, plan.date)
            step("sync_reporting", True, f"{rep.sync.get('delivered')} delivered, {rep.sync.get('pending')} queued")
        except Exception as exc:  # noqa: BLE001 -- reporting can never block the close
            step("sync_reporting", True, f"sync failed ({type(exc).__name__}); jobs remain queued")
        rt.stop("system", f"daily close {plan.date}")
        rep.status = "CLOSED"
        step("close_session", rt.state == S.CLOSED)
        if self.prospective is not None:
            try:
                self.prospective.finalize(rt)  # FINAL = IMMUTABLE
                step("finalize_evidence", True, "package hashed, made read-only and recorded")
                rep.post_close = self.prospective.after_close(self, rt, plan)
            except Exception as exc:  # noqa: BLE001 -- the day is closed either way; the failure is recorded loudly
                step("finalize_evidence", False, f"{type(exc).__name__}: {exc}"[:200])
                from apex.ops.incidents import IncidentClass, IssueType, Severity
                self.prospective.incidents.open("evidence", IncidentClass.INFRASTRUCTURE, IssueType.OPERATIONAL_ISSUE, Severity.ERROR, f"evidence for {sid} could not be finalized: {type(exc).__name__}",
                                                session_id=sid, dedupe_key=f"finalize-{sid}")
        self._audit(AuditEventType.DAILY_CLOSE, "daily_close", {"session_id": sid, "date": plan.date}, {"status": "CLOSED", "steps": len(rep.steps)})
        self.metrics.stop()
        ops.audit.record_once(AuditEventType.HEARTBEAT, "metrics", SYSTEM_VERSION, {"session_id": sid, "kind": "operational_metrics"}, to_plain(self.metrics.summary()))
        return rep

    def _extras(self, rt, plan, result, acct, daily, problems, rep) -> dict | None:
        ex: dict = {}
        if self.prospective is not None:
            try:
                ex.update(self.prospective.build_extras(self, rt, plan, result, acct, daily, problems, rep.steps) or {})
            except Exception as exc:  # noqa: BLE001 -- the evidence is still written, with the failure recorded in it
                rep.steps.append(("prospective_extras", "FAILED", f"{type(exc).__name__}: {exc}"[:200]))
        if self.integration is not None:  # Phase 17: additive only -- never changes what the prospective extras above already produced
            try:
                ex["integration"] = self.integration.on_close(rt, plan, drift_new_events=self._new_drift_events(ex.get("drift") or {}))
                rep.steps.append(("integration_extras", "OK", ""))
            except Exception as exc:  # noqa: BLE001
                rep.steps.append(("integration_extras", "FAILED", f"{type(exc).__name__}: {exc}"[:200]))
        return ex or None

    def _new_drift_events(self, drift_summary: dict) -> list:
        """The full `ResearchEvent` objects the Phase 11 drift monitor JUST recorded this close (their ids are in
        `drift_summary['new_events']`) -- read back from the same store it wrote them to, never recomputed."""
        ids = set(drift_summary.get("new_events") or [])
        if not ids:
            return []
        from apex.research_lab.common import JsonlStore
        from apex.research_lab.drift import ResearchEvent
        rows = JsonlStore(self.ops.gov.root / "research_events.jsonl").read_all()
        return [ResearchEvent(**r) for r in rows if r.get("event_id") in ids]

    def _package(self, rt, rep, result, acct, daily, text, summary=None, violations=None, extras=None) -> None:
        try:
            d = build_package(self.ops, rt, result, acct, daily, text, self.metrics.summary(), self.availability.report(), summary, violations, extras)
            rep.evidence_dir = str(d)
            rep.steps.append(("evidence_package", "OK", d.name))
        except Exception as exc:  # noqa: BLE001
            rep.steps.append(("evidence_package", "FAILED", f"{type(exc).__name__}: {exc}"[:200]))

    def _fail(self, rt: PaperRuntime, rep: DC.CloseReport, reason: str) -> None:
        rep.status = "FAILED"
        self._audit(AuditEventType.INVARIANT_VIOLATION, "daily_close", {"session_id": rep.session_id, "date": rep.date, "code": "SESSION_VALIDATION_FAILED"}, reason, "ERROR")
        rt._halt("session validation failed at the daily close")  # not CLOSED: unresolved accounting is never left behind a CLOSED label
        if self.prospective is not None and self._plan is not None:
            self.prospective.on_halt(self, rt, self._plan, reason, "FAILED")

    # ------------------------------------------------------------------ multi-session
    def run(self, plans: Iterable[SessionPlan], resume_halt: tuple[str, str] | None = None) -> RunReport:
        out = RunReport()
        for p in plans:
            r = self.run_session(p, resume_halt)
            resume_halt = None  # only the first session of this launch is asked to clear the halt
            out.sessions.append(r)
            if r.status in ("STARTUP_BLOCKED", "RECOVERY_REFUSED", "HALTED", "FAILED"):
                break
            self.sync.flush()  # retry anything Base44 missed earlier
        return out


class _NoopOutcome:
    ok = True
    status = "COMMITTED"
    result = None
    error = None


class _RefusedOutcome:
    ok = False
    status = "REFUSED"
    result = None

    def __init__(self, error: str) -> None:
        self.error = error
