"""Data-freshness checks (Phase 2, spec section 6).

Freshness is judged relative to the bar's own interval, not one fixed
threshold -- 1-minute data going stale after 90 seconds is a materially
different situation than hourly data going stale after 90 seconds.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from apex.intraday.bar import BarInterval

DEFAULT_STALE_MULTIPLIER = 3.0
"""Data is considered stale once its age exceeds this many multiples of its
own bar interval -- e.g. a 5-minute bar is stale once it's >15 minutes old.
Deliberately generous rather than tuned to a specific provider's measured
latency; revisit once real latency stats exist (apex.intraday.latency)."""


def data_age(market_timestamp: pd.Timestamp, now: pd.Timestamp) -> timedelta:
    return (now - market_timestamp).to_pytimedelta()


def is_stale(
    market_timestamp: pd.Timestamp,
    now: pd.Timestamp,
    interval: BarInterval,
    multiplier: float = DEFAULT_STALE_MULTIPLIER,
) -> bool:
    return data_age(market_timestamp, now) > interval.timedelta * multiplier
