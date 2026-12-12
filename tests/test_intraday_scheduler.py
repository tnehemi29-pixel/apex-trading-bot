"""Tests for apex.intraday.scheduler.IntradayScheduler. Uses a hand-written
fake clock (matching this codebase's existing FakeDataProvider/FakeBroker
convention -- see tests/test_signal_to_order.py, tests/test_alpaca_broker.py
-- rather than a mocking library or freezegun, neither of which this repo
uses) so time can be advanced deterministically without real time.sleep.
"""

import pandas as pd
import pytest

from apex.intraday.config import EvaluationFrequency, IntradayConfig
from apex.intraday.events import EventType
from apex.intraday.scheduler import IntradayScheduler

EASTERN = "America/New_York"
REGULAR_DAY = "2024-06-10"  # ordinary Monday, no holiday, 09:30-16:00 ET


class FakeClock:
    def __init__(self, start: pd.Timestamp):
        self.now = start

    def __call__(self) -> pd.Timestamp:
        return self.now

    def advance(self, **timedelta_kwargs) -> None:
        self.now += pd.Timedelta(**timedelta_kwargs)


def _et(hour: int, minute: int = 0, date: str = REGULAR_DAY) -> pd.Timestamp:
    return pd.Timestamp(f"{date} {hour:02d}:{minute:02d}:00", tz=EASTERN)


def _scheduler(clock: FakeClock, frequency=EvaluationFrequency.FIFTEEN_MINUTES) -> IntradayScheduler:
    config = IntradayConfig(evaluation_frequency=frequency)
    return IntradayScheduler(config=config, clock=clock)


def test_first_tick_inside_regular_session_emits_open_and_evaluation():
    clock = FakeClock(_et(9, 35))
    scheduler = _scheduler(clock)

    events = scheduler.tick()

    assert [e.event_type for e in events] == [EventType.MARKET_OPEN, EventType.TIME_BASED_EVALUATION]


def test_first_tick_before_open_emits_nothing():
    clock = FakeClock(_et(8, 0))  # pre-market
    scheduler = _scheduler(clock)

    assert scheduler.tick() == []


def test_no_duplicate_events_on_immediate_repeat_tick():
    clock = FakeClock(_et(9, 35))
    scheduler = _scheduler(clock)
    scheduler.tick()

    assert scheduler.tick() == []


def test_evaluation_not_due_before_configured_frequency_elapses():
    clock = FakeClock(_et(9, 35))
    scheduler = _scheduler(clock, frequency=EvaluationFrequency.FIFTEEN_MINUTES)
    scheduler.tick()  # consumes the initial MARKET_OPEN + TIME_BASED_EVALUATION

    clock.advance(minutes=5)
    assert scheduler.tick() == []


def test_evaluation_due_once_frequency_elapses():
    clock = FakeClock(_et(9, 35))
    scheduler = _scheduler(clock, frequency=EvaluationFrequency.FIFTEEN_MINUTES)
    scheduler.tick()

    clock.advance(minutes=15)
    events = scheduler.tick()

    assert [e.event_type for e in events] == [EventType.TIME_BASED_EVALUATION]


def test_market_close_emitted_on_session_transition_out_of_regular():
    clock = FakeClock(_et(15, 55))
    scheduler = _scheduler(clock)
    scheduler.tick()

    clock.advance(minutes=10)  # 16:05 -- past the 16:00 close
    events = scheduler.tick()

    assert [e.event_type for e in events] == [EventType.MARKET_CLOSE]


def test_no_evaluation_events_outside_regular_session():
    clock = FakeClock(_et(17, 0))  # post-market
    scheduler = _scheduler(clock)

    assert scheduler.tick() == []


def test_daily_frequency_holds_off_until_next_day():
    clock = FakeClock(_et(9, 35))
    scheduler = _scheduler(clock, frequency=EvaluationFrequency.DAILY)
    scheduler.tick()

    clock.advance(hours=1)
    assert scheduler.tick() == []


def test_run_forever_dispatches_events_and_respects_max_iterations():
    clock = FakeClock(_et(9, 35))
    scheduler = _scheduler(clock)
    dispatched = []

    scheduler.run_forever(on_event=dispatched.append, poll_interval_seconds=0, max_iterations=3)

    assert len(dispatched) >= 1
    assert dispatched[0].event_type == EventType.MARKET_OPEN
