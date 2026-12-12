"""Rolling data-latency statistics (Phase 2, spec section 13). "Latency"
here means received_timestamp - market_timestamp -- how stale a bar
already was by the time APEX received it, not network round-trip time.
"""

from __future__ import annotations

from collections import deque
from datetime import timedelta

import pandas as pd

DEFAULT_WINDOW = 100


class LatencyTracker:
    def __init__(self, window: int = DEFAULT_WINDOW) -> None:
        self._window = window
        self._samples: dict[str, deque] = {}

    def record(self, ticker: str, market_timestamp: pd.Timestamp, received_timestamp: pd.Timestamp) -> timedelta:
        latency = (received_timestamp - market_timestamp).to_pytimedelta()
        self._samples.setdefault(ticker, deque(maxlen=self._window)).append(latency)
        return latency

    def stats(self, ticker: str) -> dict | None:
        samples = self._samples.get(ticker)
        if not samples:
            return None
        seconds = [s.total_seconds() for s in samples]
        return {
            "count": len(seconds),
            "mean_seconds": sum(seconds) / len(seconds),
            "max_seconds": max(seconds),
            "min_seconds": min(seconds),
        }
