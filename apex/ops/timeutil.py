"""Centralized time handling (Phase 10, section 7).

Every decision-critical event keeps three timestamps: `market_timestamp` (when the market event happened), `received_timestamp` (when APEX
received it) and `evaluation_timestamp` (when APEX evaluated it). The invariant for anything used in a decision is

    market_timestamp <= received_timestamp <= evaluation_timestamp <= cycle time (`now`)

and every timestamp that reaches decision-critical logic must be timezone-aware. A naive timestamp is refused, never assumed to be UTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable

import pandas as pd

MARKET_TZ = "America/New_York"


class TimeIntegrityError(ValueError):
    """A timestamp is naive, missing, or would let a decision consume information from the future."""


@dataclass(frozen=True)
class EventTimes:
    market_timestamp: pd.Timestamp
    evaluation_timestamp: pd.Timestamp
    received_timestamp: pd.Timestamp | None = None


def require_aware(ts: Any, name: str = "timestamp") -> pd.Timestamp:
    if ts is None:
        raise TimeIntegrityError(f"{name} is missing")
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        raise TimeIntegrityError(f"{name} {t} is timezone-naive; decision-critical timestamps must be tz-aware")
    if pd.isna(t):
        raise TimeIntegrityError(f"{name} is NaT")
    return t.tz_convert("UTC")


def event_time_problems(t: EventTimes, now: pd.Timestamp | None = None) -> list[str]:
    """Empty when the event may be used in a decision at `now`."""
    problems: list[str] = []
    try:
        m = require_aware(t.market_timestamp, "market_timestamp")
        e = require_aware(t.evaluation_timestamp, "evaluation_timestamp")
        r = require_aware(t.received_timestamp, "received_timestamp") if t.received_timestamp is not None else None
        n = require_aware(now, "now") if now is not None else None
    except TimeIntegrityError as exc:
        return [str(exc)]
    if m > e:
        problems.append(f"market_timestamp {m} is after evaluation_timestamp {e}")
    if r is not None:
        if m > r:
            problems.append(f"market_timestamp {m} is after received_timestamp {r}")
        if r > e:
            problems.append(f"received_timestamp {r} is after evaluation_timestamp {e}")
    if n is not None and e > n:
        problems.append(f"evaluation_timestamp {e} is after the cycle time {n}: a stage would consume a later timestamp")
    return problems


def cycle_input_problems(observations: Iterable[Any], market_data: dict, now: Any) -> list[str]:
    """Causality + tz-awareness of one cycle's inputs. Duck-typed over SignalObservation / MarketDataSlice."""
    problems: list[str] = []
    try:
        n = require_aware(now, "now")
    except TimeIntegrityError as exc:
        return [str(exc)]
    for o in observations:
        problems += [f"observation {o.ticker}: {p}" for p in event_time_problems(EventTimes(o.market_timestamp, o.evaluation_timestamp, getattr(o, "received_timestamp", None)), n)]
    for ticker, s in market_data.items():
        bar = getattr(s, "bar", None)
        if bar is not None:
            problems += [f"bar {ticker}: {p}" for p in event_time_problems(EventTimes(bar.market_timestamp, n, getattr(bar, "received_timestamp", None)), n)]
        quote = getattr(s, "quote", None)
        if quote is not None:
            problems += [f"quote {ticker}: {p}" for p in event_time_problems(EventTimes(quote.market_timestamp, n, getattr(quote, "received_timestamp", None)), n)]
    return problems


def check_cycle_inputs(observations: Iterable[Any], market_data: dict, now: Any) -> None:
    problems = cycle_input_problems(observations, market_data, now)
    if problems:
        raise TimeIntegrityError("; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))


def session_date(ts: Any, tz: str = MARKET_TZ) -> str:
    """Market-local calendar date of an instant (the trading day it belongs to)."""
    return str(require_aware(ts).tz_convert(tz).date())


@lru_cache(maxsize=4096)
def _session_bounds(date: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    from apex.intraday.market_calendar import get_calendar
    sched = get_calendar().schedule(start_date=date, end_date=date)
    if sched.empty:
        return None
    return pd.Timestamp(sched.iloc[0]["market_open"]).tz_convert("UTC"), pd.Timestamp(sched.iloc[0]["market_close"]).tz_convert("UTC")


def session_bounds(date: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """(open, close) in UTC for a trading day, or None on a weekend / holiday. Honors early closes."""
    return _session_bounds(str(date))


def is_regular_session(ts: Any) -> bool:
    t = require_aware(ts)
    b = session_bounds(session_date(t))
    return b is not None and b[0] <= t < b[1]
