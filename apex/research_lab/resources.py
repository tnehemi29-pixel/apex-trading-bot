"""Resource controls for research jobs (spec section 34): a runaway job must not
disrupt the paper-trading engine. The runner checks the budget between stages and
inside fold loops; exceeding any limit raises `ResourceLimitExceeded`, which the
runner records as a structured FAILED experiment (with partial results kept).
Research runs in its own process (scripts/run_research_worker.py); nothing here
touches the paper engine.
"""

from __future__ import annotations

import sys
import time
from typing import Callable

from apex.research_lab.common import ResourceLimitExceeded
from apex.research_lab.spec import ResourceLimits


def peak_memory_mb() -> float:
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024  # macOS reports bytes, Linux kilobytes
    except Exception:
        return 0.0


class Budget:
    def __init__(self, limits: ResourceLimits, clock: Callable[[], float] = time.monotonic, memory_probe: Callable[[], float] = peak_memory_mb) -> None:
        self.limits = limits
        self._clock = clock
        self._memory = memory_probe
        self._start = clock()

    def elapsed(self) -> float:
        return self._clock() - self._start

    def check(self, where: str = "") -> None:
        if self.elapsed() > self.limits.max_runtime_seconds:
            raise ResourceLimitExceeded(f"max_runtime_seconds={self.limits.max_runtime_seconds} exceeded at {where or 'checkpoint'}")
        if self.limits.max_memory_mb is not None and self._memory() > self.limits.max_memory_mb:
            raise ResourceLimitExceeded(f"max_memory_mb={self.limits.max_memory_mb} exceeded at {where or 'checkpoint'}")

    def check_rows(self, rows: int) -> None:
        if rows > self.limits.max_dataset_rows:
            raise ResourceLimitExceeded(f"dataset of {rows} rows exceeds max_dataset_rows={self.limits.max_dataset_rows}")
