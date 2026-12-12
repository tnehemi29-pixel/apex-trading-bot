"""Tests for apex.intraday.market_calendar. Uses fixed historical dates
(not "today") so results are deterministic and don't depend on live data --
pandas_market_calendars computes schedules from published exchange rules,
not a network call, so these dates are stable regardless of when the test
runs.
"""

import pandas as pd
import pytest

from apex.intraday.market_calendar import MarketSession, classify_session, is_trading_day

EASTERN = "America/New_York"

# 2024-06-10 is a Monday with no holiday -- an ordinary full trading day
# (open 09:30, close 16:00 ET).
REGULAR_DAY = "2024-06-10"
# 2024-06-08 is a Saturday.
WEEKEND_DAY = "2024-06-08"
# 2024-12-25 is Christmas Day -- an NYSE holiday.
HOLIDAY = "2024-12-25"
# 2024-11-29 (day after Thanksgiving) is a scheduled early close, 13:00 ET.
EARLY_CLOSE_DAY = "2024-11-29"


def _et(date: str, hour: int, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(f"{date} {hour:02d}:{minute:02d}:00", tz=EASTERN)


def test_regular_session_during_market_hours():
    assert classify_session(_et(REGULAR_DAY, 10, 0)) == MarketSession.REGULAR
    assert classify_session(_et(REGULAR_DAY, 15, 59)) == MarketSession.REGULAR


def test_pre_market_before_open():
    assert classify_session(_et(REGULAR_DAY, 8, 0)) == MarketSession.PRE_MARKET


def test_post_market_after_close():
    assert classify_session(_et(REGULAR_DAY, 17, 0)) == MarketSession.POST_MARKET


def test_closed_outside_extended_hours():
    assert classify_session(_et(REGULAR_DAY, 2, 0)) == MarketSession.CLOSED
    assert classify_session(_et(REGULAR_DAY, 22, 0)) == MarketSession.CLOSED


def test_closed_on_weekend():
    assert classify_session(_et(WEEKEND_DAY, 10, 0)) == MarketSession.CLOSED
    assert not is_trading_day(_et(WEEKEND_DAY, 10, 0))


def test_closed_on_holiday():
    assert classify_session(_et(HOLIDAY, 10, 0)) == MarketSession.CLOSED
    assert not is_trading_day(_et(HOLIDAY, 10, 0))


def test_early_close_day_regular_session_ends_at_scheduled_close():
    # 12:30 ET is still inside the regular session on a 13:00 early close.
    assert classify_session(_et(EARLY_CLOSE_DAY, 12, 30)) == MarketSession.REGULAR
    # 13:30 ET is past the actual scheduled close, even though it would be
    # well within regular hours on an ordinary day -- this is exactly the
    # case a hand-rolled "9:30-16:00" rule would get wrong.
    assert classify_session(_et(EARLY_CLOSE_DAY, 13, 30)) == MarketSession.POST_MARKET


def test_is_trading_day_true_on_ordinary_day():
    assert is_trading_day(_et(REGULAR_DAY, 10, 0))


def test_requires_timezone_aware_timestamp():
    naive = pd.Timestamp(f"{REGULAR_DAY} 10:00:00")
    with pytest.raises(ValueError):
        classify_session(naive)
