"""NYSE trading-calendar and market-session classification.

Phase 1 of the planned continuous intraday engine (see
research/intraday_v1_spec.md). Pure calendar/session logic only -- no data
ingestion, no signal evaluation, no trading. Backed by
pandas_market_calendars so holidays and early closes (half days, e.g. the
day before Thanksgiving) are handled by a maintained, authoritative
calendar rather than a hand-rolled holiday list -- nothing in the codebase
had any market-hours awareness before this module (the once-daily job
simply runs whenever its external scheduler fires).
"""

from __future__ import annotations

from datetime import timedelta
from enum import Enum
from functools import lru_cache

import pandas as pd
import pandas_market_calendars as mcal

DEFAULT_CALENDAR_NAME = "XNYS"  # NYSE, per pandas_market_calendars naming
EASTERN = "America/New_York"

# Standard US-equities extended-hours window. APEX does not trade in either
# extended window today (see MarketSession docstring and spec section 4) --
# this only affects how `now` is classified, not any trading decision.
PRE_MARKET_START_OFFSET = timedelta(hours=5, minutes=30)  # 4:00 ET given a 9:30 open
POST_MARKET_END_OFFSET = timedelta(hours=4)  # 8:00 PM ET given a 4:00 PM close


class MarketSession(str, Enum):
    """PRE_MARKET / POST_MARKET are the standard US extended-hours windows
    around the NYSE's actual scheduled open/close for that date (which may
    be an early close). CLOSED covers weekends, holidays, and anything
    outside the extended-hours window. The default trading window for
    intraday evaluation is REGULAR only (spec section 4).
    """
    PRE_MARKET = "PRE_MARKET"
    REGULAR = "REGULAR"
    POST_MARKET = "POST_MARKET"
    CLOSED = "CLOSED"


@lru_cache(maxsize=4)
def get_calendar(name: str = DEFAULT_CALENDAR_NAME) -> mcal.MarketCalendar:
    return mcal.get_calendar(name)


def _todays_schedule(now: pd.Timestamp, calendar: mcal.MarketCalendar) -> pd.Series | None:
    """Returns the single-day schedule row (market_open/market_close,
    tz-aware) for `now`'s calendar date, or None if that date is not a
    trading day (weekend or holiday).
    """
    date = now.tz_convert(EASTERN).normalize()
    schedule = calendar.schedule(start_date=date, end_date=date)
    if schedule.empty:
        return None
    return schedule.iloc[0]


def is_trading_day(now: pd.Timestamp, calendar: mcal.MarketCalendar | None = None) -> bool:
    calendar = calendar or get_calendar()
    return _todays_schedule(now, calendar) is not None


def classify_session(now: pd.Timestamp, calendar: mcal.MarketCalendar | None = None) -> MarketSession:
    """Classifies `now` (must be tz-aware) using the NYSE calendar's actual
    scheduled open/close for that date -- correctly handles holidays
    (CLOSED all day) and early closes without a hand-maintained holiday list.
    """
    if now.tzinfo is None:
        raise ValueError("classify_session requires a timezone-aware timestamp")

    calendar = calendar or get_calendar()
    row = _todays_schedule(now, calendar)
    if row is None:
        return MarketSession.CLOSED

    market_open = row["market_open"]
    market_close = row["market_close"]
    pre_open = market_open - PRE_MARKET_START_OFFSET
    post_close = market_close + POST_MARKET_END_OFFSET

    if now < pre_open or now >= post_close:
        return MarketSession.CLOSED
    if now < market_open:
        return MarketSession.PRE_MARKET
    if now < market_close:
        return MarketSession.REGULAR
    return MarketSession.POST_MARKET
