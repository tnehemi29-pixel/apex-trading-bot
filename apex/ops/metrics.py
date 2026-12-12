"""Operational metrics and availability (Phase 10, sections 27-30). These describe how the SYSTEM ran, never how the strategy performed.

Bounded by construction: latency samples live in fixed-size deques and counters are integers, so a soak run cannot grow this state.
Wall-clock latency uses an injectable `perf` callable (default `time.perf_counter`), independent of the market/audit clock, so tests are exact.
"""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator

STAGES = ("cycle", "data", "decision", "execution", "storage", "base44", "research_job", "data_age")


@dataclass
class LatencyStat:
    max_samples: int = 512
    count: int = 0
    total: float = 0.0
    maximum: float = 0.0
    recent: deque = field(default_factory=deque)

    def add(self, x: float) -> None:
        self.count += 1
        self.total += x
        self.maximum = max(self.maximum, x)
        self.recent.append(x)
        while len(self.recent) > self.max_samples:
            self.recent.popleft()

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None

    def summary(self) -> dict:
        return {"count": self.count, "mean": self.mean, "max": self.maximum if self.count else None, "samples_kept": len(self.recent)}


class OperationalMetrics:
    def __init__(self, perf: Callable[[], float] = time.perf_counter, max_samples: int = 512) -> None:
        self._perf = perf
        self.stats = {s: LatencyStat(max_samples) for s in STAGES}
        self.counters: dict[str, int] = {"events_processed": 0, "cycles": 0, "errors": 0, "warnings": 0, "recoveries": 0, "orders": 0, "fills": 0, "snapshots": 0, "sessions": 0,
                                         "research_tasks": 0, "data_issues": 0, "skipped_duplicates": 0}
        self._t0: float | None = None
        self._t1: float | None = None

    # ------------------------------------------------------------------ recording
    def start(self) -> None:
        if self._t0 is None:
            self._t0 = self._perf()

    def stop(self) -> None:
        self._t1 = self._perf()

    @contextmanager
    def timer(self, stage: str) -> Iterator[None]:
        t = self._perf()
        try:
            yield
        finally:
            self.stats[stage].add(self._perf() - t)

    def observe(self, stage: str, value: float) -> None:
        self.stats[stage].add(float(value))

    def incr(self, name: str, n: int = 1) -> None:
        self.counters[name] = self.counters.get(name, 0) + n

    # ------------------------------------------------------------------ reporting
    @property
    def wall_seconds(self) -> float:
        if self._t0 is None:
            return 0.0
        return (self._t1 if self._t1 is not None else self._perf()) - self._t0

    def summary(self) -> dict:
        c = self.counters
        wall = self.wall_seconds
        cyc = self.stats["cycle"]
        attempts = c["cycles"] + c["errors"]
        return {
            "events_processed": c["events_processed"], "events_per_second": (c["events_processed"] / wall) if wall > 0 else None,
            "average_cycle_latency_seconds": cyc.mean, "maximum_cycle_latency_seconds": cyc.maximum if cyc.count else None,
            "data_latency_seconds": self.stats["data"].summary(), "market_data_age_seconds": self.stats["data_age"].summary(),
            "decision_latency_seconds": self.stats["decision"].summary(), "execution_simulation_latency_seconds": self.stats["execution"].summary(),
            "storage_latency_seconds": self.stats["storage"].summary(), "base44_latency_seconds": self.stats["base44"].summary(),
            "research_job_duration_seconds": self.stats["research_job"].summary(), "error_rate": (c["errors"] / attempts) if attempts else 0.0,
            "recovery_count": c["recoveries"], "counters": dict(c), "wall_seconds": wall,
        }


# ====================================================================== availability
INACTIVE = "INACTIVE_OUTSIDE_MARKET"
COMPONENTS = ("data", "decision", "paper_execution", "storage", "research_worker", "base44")


class AvailabilityTracker:
    """Per-cycle availability of each capability while the market is open. A component whose value is None for a cycle is 'not applicable'
    (e.g. the research worker was deliberately not running) and is excluded from its ratio rather than counted against the system."""

    def __init__(self) -> None:
        self.market_seconds = 0.0
        self.observed_seconds = 0.0
        self.inactive_seconds = 0.0
        self.up: dict[str, float] = dict.fromkeys(COMPONENTS, 0.0)
        self.down: dict[str, float] = dict.fromkeys(COMPONENTS, 0.0)
        self.system_unavailable_seconds = 0.0
        self.cycles = 0

    def record_market_interval(self, seconds: float, status: dict[str, bool | None]) -> None:
        self.market_seconds += seconds
        self.observed_seconds += seconds
        self.cycles += 1
        for k in COMPONENTS:
            v = status.get(k)
            if v is True:
                self.up[k] += seconds
            elif v is False:
                self.down[k] += seconds
        if any(status.get(k) is False for k in ("data", "decision", "paper_execution", "storage")):
            self.system_unavailable_seconds += seconds

    def merge(self, other: "AvailabilityTracker") -> None:
        self.market_seconds += other.market_seconds
        self.observed_seconds += other.observed_seconds
        self.inactive_seconds += other.inactive_seconds
        self.system_unavailable_seconds += other.system_unavailable_seconds
        self.cycles += other.cycles
        for k in COMPONENTS:
            self.up[k] += other.up[k]
            self.down[k] += other.down[k]

    def record_inactive(self, seconds: float) -> None:
        """Time deliberately outside the trading session (overnight, weekend, holiday, pre-open): NOT unavailability."""
        self.inactive_seconds += max(0.0, seconds)

    def report(self) -> dict:
        comps = {}
        for k in COMPONENTS:
            tot = self.up[k] + self.down[k]
            comps[k] = {"available_seconds": self.up[k], "unavailable_seconds": self.down[k], "availability": (self.up[k] / tot) if tot else None}
        m = self.market_seconds
        return {"market_session_seconds": m, "market_session_uptime": ((m - self.system_unavailable_seconds) / m) if m else None,
                "system_unavailable_seconds": self.system_unavailable_seconds, "trading_intentionally_inactive_seconds": self.inactive_seconds, "inactive_label": INACTIVE,
                "components": comps, "cycles": self.cycles}
