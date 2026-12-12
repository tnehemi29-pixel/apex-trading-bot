"""Soak / long-run harness (Phase 10, sections 26-28): N deterministic trading sessions through the REAL system loop.

Everything on the trading path is the production code: the validated feed, the frozen-V1 signal source (built from the ACTIVE artifact), the paper runtime,
the daily close, evidence, sync. Only the market is synthetic (`apex.ops.simulation`, labeled SIMULATED). After the run the whole run is reconciled and
state-stability figures are reported.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from apex.ops import daily_close as DC
from apex.ops.faults import FaultInjector
from apex.ops.feed import ValidatedFeed
from apex.ops.metrics import AvailabilityTracker, OperationalMetrics
from apex.ops.runtime import RuntimeConfig, SimulatedCrash
from apex.ops.signals import FrozenV1SignalSource, load_frozen_definition
from apex.ops.simulation import SimulatedSource, SyntheticMarket
from apex.ops.system import PaperSystem, RunReport, SessionPlan, SystemConfig, regular_session_plan
from apex.ops.context import OpsContext


def make_system(ops: OpsContext, market: SyntheticMarket, source: SimulatedSource | None = None, sinks: Any = None, fault_hook: Callable[[str], None] | None = None,
                runtime: RuntimeConfig | None = None, metrics: OperationalMetrics | None = None, feed: ValidatedFeed | None = None,
                config_overrides: dict | None = None, prospective=None, integration=None) -> PaperSystem:
    src = source or SimulatedSource(market)
    feed = feed or ValidatedFeed(src, market.interval, max_age_seconds=float(pd.Timedelta(market.interval.timedelta).total_seconds()) * 1.5)

    def factory(manifest):
        d = load_frozen_definition(ops.gov, manifest.artifact_hash)
        return FrozenV1SignalSource(d, market.history, manifest.model_version, manifest.strategy_version)
    cfg = SystemConfig(interval=market.interval, runtime=runtime or RuntimeConfig(snapshot_every_n_cycles=4, data_provider="simulated", bar_frequency=market.interval.value,
                                                                                   max_data_age_seconds=float(pd.Timedelta(market.interval.timedelta).total_seconds()) * 1.5),
                       **(config_overrides or {}))
    return PaperSystem(ops, cfg, feed, factory, sinks, fault_hook, metrics or OperationalMetrics(),
                       benchmarks=lambda date: {"SPY": market.daily_closes("SPY").set_axis(market.daily_closes("SPY").index.normalize())}, prospective=prospective, integration=integration)


@dataclass
class SoakReport:
    sessions_requested: int
    run: RunReport
    counts: dict[str, int] = field(default_factory=dict)
    stability: list[dict] = field(default_factory=list)
    final_problems: list[str] = field(default_factory=list)
    restarts: int = 0
    wall_seconds: float = 0.0
    metrics: dict = field(default_factory=dict)
    availability: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.run.ok and len(self.run.sessions) == self.sessions_requested and not self.final_problems


class SoakHarness:
    def __init__(self, ops: OpsContext, market: SyntheticMarket, sinks: Any = None, restart_every: int | None = None, restart_point: str = "after_fill",
                 research_hook: Callable[[int, OpsContext], None] | None = None, shadow_hook: Callable[[int, OpsContext], None] | None = None,
                 source_factory: Callable[[SyntheticMarket], SimulatedSource] | None = None, runtime: RuntimeConfig | None = None) -> None:
        self.ops, self.market, self.sinks = ops, market, sinks
        self.restart_every, self.restart_point = restart_every, restart_point
        self.research_hook, self.shadow_hook = research_hook, shadow_hook
        self.source_factory = source_factory or (lambda m: SimulatedSource(m))
        self.runtime = runtime
        self.metrics = OperationalMetrics()
        self.availability = AvailabilityTracker()  # across the whole run; overnight / weekend gaps are recorded as INACTIVE, not as unavailability

    def _system(self, hook=None, source=None) -> PaperSystem:
        return make_system(self.ops, self.market, source or self.source_factory(self.market), self.sinks, hook, self.runtime, self.metrics)

    def _stability_row(self, i: int, system: PaperSystem) -> dict:
        rt = system.rt
        eng = rt.engine if rt else None
        return {
            "session": i,
            "order_history": len(eng.order_history) if eng else 0,
            "active_reservations": sum(1 for r in eng.ledger._reservations.values() if r.status.name == "ACTIVE") if eng else 0,
            "open_positions": len(eng.position_registry.open_positions()) if eng else 0,
            "signal_states": len(getattr(eng.signal_state_engine, "_states", {})) if eng else 0,
            "feed_tracked_tickers": len(system.feed.last_accepted),
            "seen_event_keys": len(system._seen_events),
            "signal_fits_cached": len(getattr(system.source, "_fits", {})),
            "sync_pending": len(system.sync.queue.pending()),
            "audit_records": len(self.ops.audit.read()),
            "snapshots_on_disk": len(list((self.ops.paper_dir / "sessions" / (rt.session.session_id if rt and rt.session else "-") / "snapshots").glob("snap_*.json"))) if rt else 0,
            "metric_samples_kept": sum(s.summary()["samples_kept"] for s in self.metrics.stats.values()),
        }

    def run(self) -> SoakReport:
        t0 = time.perf_counter()
        report = RunReport()
        stability: list[dict] = []
        restarts = 0
        last_system: PaperSystem | None = None
        plan_prev: SessionPlan | None = None
        for i, date in enumerate(self.market.dates):
            plan = regular_session_plan(date, self.market.interval)
            armed = self.restart_every is not None and i % self.restart_every == self.restart_every - 1
            system = self._system(FaultInjector(self.restart_point, 2) if armed else None)
            try:
                rep = system.run_session(plan)
            except SimulatedCrash:
                self.availability.merge(system.availability)  # the cycles the dead process did complete still count
                restarts += 1  # (the recovery itself is counted by PaperSystem when the new process recovers the session)
                system = self._system(None)  # a NEW process: nothing in memory survives
                rep = system.run_session(plan)
            report.sessions.append(rep)
            self.availability.merge(system.availability)
            if i > 0 and plan_prev is not None:
                prev_close = plan_prev.cycle_times[-1]
                self.availability.record_inactive((plan.cycle_times[0] - pd.Timedelta(self.market.interval.timedelta) - prev_close).total_seconds())
            plan_prev = plan
            last_system = system
            if self.research_hook:
                self.research_hook(i, self.ops)
            if self.shadow_hook:
                self.shadow_hook(i, self.ops)
            system.sync.flush()
            stability.append(self._stability_row(i, system))
            if not rep.ok:
                break
        problems: list[str] = []
        counts: dict[str, int] = {}
        if last_system is not None and last_system.rt is not None and last_system.rt.engine is not None:
            problems = DC.structural_reconciliation(last_system.rt)
            import pandas as pd_
            st = last_system.rt.stores_dir
            counts = {name: (len(pd_.read_csv(st / f)) if (st / f).exists() else 0) for name, f in (("orders", "paper_orders.csv"), ("fills", "paper_fills.csv"),
                                                                                                    ("trades_opened", "trade_ledger.csv"), ("trades_closed", "closed_trades.csv"),
                                                                                                    ("portfolio_snapshots", "portfolio_states.csv"), ("position_snapshots", "position_snapshots.csv"))}
        self.metrics.stop()
        s = self.metrics.summary()
        counts.update({"events": s["counters"]["events_processed"], "cycles": s["counters"]["cycles"], "errors": s["counters"]["errors"], "warnings": s["counters"]["data_issues"],
                       "recoveries": s["counters"]["recoveries"], "research_tasks": s["counters"]["research_tasks"], "sessions": len(report.sessions)})
        return SoakReport(len(self.market.dates), report, counts, stability, problems, restarts, time.perf_counter() - t0, s, self.availability.report())
