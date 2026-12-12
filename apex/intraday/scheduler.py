"""Phase 1: event-driven scheduler for the continuous intraday engine (see
research/intraday_v1_spec.md).

This module only decides *when* an evaluation should happen and emits the
corresponding session/timing events -- it does not fetch data, compute
signals, size positions, or trade (those are later phases, and none of them
exist yet). `IntradayScheduler.tick()` is a pure function of "now" (via a
real or injected clock), which makes the scheduling logic itself fully
testable without real time.sleep or a live market feed. `run_forever` is a
thin, intentionally dumb wrapper that polls `tick()` on an interval so the
process is not a tight CPU loop (spec section 2) -- all real logic lives in
`tick()`, not here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from apex.intraday.config import IntradayConfig
from apex.intraday.events import Event, EventType
from apex.intraday.market_calendar import MarketSession, classify_session, get_calendar

DEFAULT_POLL_INTERVAL_SECONDS = 15.0


def _default_clock() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York")


@dataclass
class IntradayScheduler:
    """Call `tick()` repeatedly (directly, in tests, or via `run_forever` in
    production) to advance the scheduler and receive due events.

    On startup, if the scheduler's first tick already lands inside the
    configured trading_session (e.g. a process restart mid-session), it
    emits one MARKET_OPEN on that first tick -- Phase 1 does not try to
    distinguish "genuine session open" from "process just started
    mid-session," and downstream initialization (spec section 20) should be
    idempotent regardless of which one occurred.
    """
    config: IntradayConfig = field(default_factory=IntradayConfig)
    clock: Callable[[], pd.Timestamp] = _default_clock
    calendar: Any = None  # pandas_market_calendars.MarketCalendar; resolved from config.calendar_name if None

    def __post_init__(self) -> None:
        if self.calendar is None:
            self.calendar = get_calendar(self.config.calendar_name)
        self._prev_session: MarketSession | None = None
        self._last_evaluation: pd.Timestamp | None = None

    def tick(self) -> list[Event]:
        """Advances the scheduler by one poll and returns any events that
        should now be processed. Safe to call as often as desired: it only
        emits MARKET_OPEN/MARKET_CLOSE on an actual session transition, and
        TIME_BASED_EVALUATION at most once per configured
        evaluation_frequency, so rapid repeated calls never duplicate events.
        """
        now = self.clock()
        session = classify_session(now, self.calendar)
        events: list[Event] = []

        if session != self._prev_session:
            if session == MarketSession.REGULAR:
                events.append(Event(EventType.MARKET_OPEN, now))
            elif self._prev_session == MarketSession.REGULAR:
                events.append(Event(EventType.MARKET_CLOSE, now))
            self._prev_session = session

        if session == self.config.trading_session:
            due = (
                self._last_evaluation is None
                or (now - self._last_evaluation) >= self.config.evaluation_frequency.value
            )
            if due:
                events.append(Event(EventType.TIME_BASED_EVALUATION, now))
                self._last_evaluation = now

        return events

    def run_forever(
        self,
        on_event: Callable[[Event], None],
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        max_iterations: int | None = None,
    ) -> None:
        """Polls `tick()` on a fixed interval and dispatches each due event
        to `on_event`, forever (or `max_iterations` times, for manual
        control / testing). Deliberately trivial -- all scheduling logic
        lives in `tick()`.
        """
        iterations = 0
        while max_iterations is None or iterations < max_iterations:
            for event in self.tick():
                on_event(event)
            iterations += 1
            if max_iterations is None or iterations < max_iterations:
                time.sleep(poll_interval_seconds)
