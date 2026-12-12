"""Phase 2: intraday market-data engine (see research/intraday_v1_spec.md).

Orchestrates a MarketDataProvider + cache + persistent store + validation +
freshness + latency tracking + retry/backoff, emitting the same Event/
EventType vocabulary apex.intraday.scheduler.IntradayScheduler uses (Phase
1) so a future phase can dispatch both through one loop -- that wiring is
NOT done here; Phase 2 ends at "validated intraday data available" (spec
section 16). This module does not compute features, generate signals, or
trade.

`poll()` is the single entry point, analogous to
IntradayScheduler.tick(): call it once per external loop iteration and it
performs at most one incremental fetch per ticker. It never blocks or
sleeps, even during a provider outage -- a ticker whose provider calls are
currently backing off is simply skipped until its backoff window elapses
(spec section 11), so this stays compatible with an event-driven, non-tight
loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from apex.intraday import store
from apex.intraday.bar import Bar
from apex.intraday.cache import BarCache
from apex.intraday.data_config import DataConfig
from apex.intraday.events import Event, EventType
from apex.intraday.freshness import is_stale
from apex.intraday.latency import LatencyTracker
from apex.intraday.providers.base import MarketDataProvider
from apex.intraday.validation import validate_bars


def _default_clock() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


@dataclass
class _TickerState:
    consecutive_failures: int = 0
    next_retry_at: pd.Timestamp | None = None
    healthy: bool = True


class MarketDataEngine:
    def __init__(
        self,
        provider: MarketDataProvider,
        config: DataConfig | None = None,
        cache: BarCache | None = None,
        clock: Callable[[], pd.Timestamp] = _default_clock,
    ) -> None:
        self.provider = provider
        self.config = config or DataConfig()
        self.cache = cache or BarCache()
        self.clock = clock
        self.latency = LatencyTracker()
        self._bar_store_path = Path(self.config.bar_store_path)
        self._subscribers: list[Callable[[str, Bar], None]] = []
        self._state: dict[str, _TickerState] = {t: _TickerState() for t in self.config.universe}
        self._connected = False

    def subscribe(self, callback: Callable[[str, Bar], None]) -> None:
        """Registers a callback invoked with (ticker, bar) for every new,
        validated bar -- the incremental feature-update hook (spec section
        9: `on_new_bar`). No feature computation happens in this module;
        this is purely the plumbing a future feature engine (Phase 3+)
        would attach to.
        """
        self._subscribers.append(callback)

    def connect(self) -> None:
        self.provider.connect()
        self._connected = True

    def disconnect(self) -> None:
        self.provider.disconnect()
        self._connected = False

    def recover(self) -> list[Event]:
        """Restart recovery (spec section 15): for each ticker, find the
        last stored bar timestamp and backfill everything since then, up to
        now, into both the cache and the store, instead of silently
        starting from "now" and losing the gap. Safe to call even if
        nothing was ever stored (backfills a bounded lookback window).
        """
        events: list[Event] = []
        now = self.clock()
        for ticker in self.config.universe:
            last_ts = store.last_bar_timestamp(self._bar_store_path, ticker, self.config.bar_interval)
            start = last_ts if last_ts is not None else now - self.config.bar_interval.timedelta * 50
            try:
                bars = self.provider.get_bars(ticker, self.config.bar_interval, start, now)
            except Exception as exc:
                events.append(Event(EventType.DATA_INVALID, now, ticker, {"reason": f"recovery fetch failed: {exc}"}))
                continue
            new_bars = [b for b in bars if last_ts is None or b.market_timestamp > last_ts]
            events.extend(self._ingest(ticker, new_bars, now))
        return events

    def poll(self) -> list[Event]:
        """One non-blocking pass over the whole universe."""
        events: list[Event] = []
        now = self.clock()
        for ticker in self.config.universe:
            events.extend(self._poll_ticker(ticker, now))
        return events

    def _poll_ticker(self, ticker: str, now: pd.Timestamp) -> list[Event]:
        state = self._state[ticker]
        if state.next_retry_at is not None and now < state.next_retry_at:
            return []  # still backing off -- do not hammer the provider

        last_ts = self.cache.last_timestamp(ticker) or store.last_bar_timestamp(
            self._bar_store_path, ticker, self.config.bar_interval,
        )
        start = last_ts if last_ts is not None else now - self.config.bar_interval.timedelta * 3

        try:
            bars = self.provider.get_bars(ticker, self.config.bar_interval, start, now)
        except Exception as exc:
            return self._record_failure(ticker, now, str(exc))

        events = self._record_success(ticker, now)
        new_bars = [b for b in bars if last_ts is None or b.market_timestamp > last_ts]
        events.extend(self._ingest(ticker, new_bars, now))

        if not new_bars:
            latest = self.cache.latest_bar(ticker)
            if latest is not None and is_stale(
                latest.market_timestamp, now, self.config.bar_interval, self.config.stale_multiplier,
            ):
                events.append(Event(EventType.DATA_STALE, now, ticker, {
                    "age_seconds": (now - latest.market_timestamp).total_seconds(),
                }))

        events.extend(self._poll_quote(ticker, now))
        return events

    def _ingest(self, ticker: str, bars: list[Bar], now: pd.Timestamp) -> list[Event]:
        events: list[Event] = []
        if not bars:
            return events

        validation = validate_bars(bars)
        for w in validation.warnings:
            events.append(Event(EventType.DATA_INVALID, now, ticker, {"warning": w}))
        if not validation.valid:
            for e in validation.errors:
                events.append(Event(EventType.DATA_INVALID, now, ticker, {"error": e}))
            return events  # fails closed -- never cache or store an invalid batch

        store.append_bars(self._bar_store_path, bars)
        for bar in bars:
            if not self.cache.add_bar(bar):
                continue  # duplicate of the last cached bar -- no event, no re-store
            self.latency.record(ticker, bar.market_timestamp, bar.received_timestamp)
            events.append(Event(EventType.NEW_BAR, now, ticker, {"bar": bar}))
            for callback in self._subscribers:
                callback(ticker, bar)
        return events

    def _poll_quote(self, ticker: str, now: pd.Timestamp) -> list[Event]:
        try:
            quote = self.provider.get_quote(ticker)
        except Exception:
            return []  # quote failures don't drive bar-level health/backoff state
        if quote is None:
            return []
        previous = self.cache.latest_quote(ticker)
        self.cache.set_quote(quote)
        if previous is None or previous.last is None or quote.last is None or not previous.last:
            return []
        change = abs(quote.last - previous.last) / previous.last
        if change >= self.config.quote_change_threshold:
            return [Event(EventType.QUOTE_CHANGE, now, ticker, {"previous": previous.last, "current": quote.last})]
        return []

    def _record_failure(self, ticker: str, now: pd.Timestamp, reason: str) -> list[Event]:
        state = self._state[ticker]
        state.consecutive_failures += 1
        backoff = min(
            self.config.base_backoff_seconds * (2 ** (state.consecutive_failures - 1)),
            self.config.max_backoff_seconds,
        )
        state.next_retry_at = now + pd.Timedelta(seconds=backoff)

        if state.healthy and state.consecutive_failures >= self.config.unhealthy_after_failures:
            state.healthy = False
            return [Event(EventType.PROVIDER_DISCONNECTED, now, ticker, {
                "reason": reason, "consecutive_failures": state.consecutive_failures,
            })]
        return []

    def _record_success(self, ticker: str, now: pd.Timestamp) -> list[Event]:
        state = self._state[ticker]
        was_unhealthy = not state.healthy
        state.consecutive_failures = 0
        state.next_retry_at = None
        state.healthy = True
        if was_unhealthy:
            return [Event(EventType.PROVIDER_RECONNECTED, now, ticker)]
        return []
