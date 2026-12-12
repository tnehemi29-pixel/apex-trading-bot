"""Tests for apex.intraday.engine.MarketDataEngine -- the Phase 2
orchestration layer. Uses a hand-written FakeMarketDataProvider (matching
this codebase's existing FakeDataProvider/FakeBroker convention -- see
tests/test_signal_to_order.py, tests/test_alpaca_broker.py) plus a
FakeClock (matching tests/test_intraday_scheduler.py) so behavior is fully
deterministic without real network calls or real time.sleep.
"""

import pandas as pd
import pytest

from apex.intraday.bar import Bar, BarInterval
from apex.intraday.data_config import DataConfig
from apex.intraday.engine import MarketDataEngine
from apex.intraday.events import EventType
from apex.intraday.providers.base import MarketDataProvider, ProviderHealth

TICKER = "SPY"
INTERVAL = BarInterval.FIVE_MINUTES


def _bar(minute_offset: int, close=100.0, received_lag_seconds=1.0) -> Bar:
    market_ts = pd.Timestamp("2024-06-10 09:30:00", tz="UTC") + pd.Timedelta(minutes=minute_offset)
    return Bar(
        ticker=TICKER, interval=INTERVAL,
        market_timestamp=market_ts, received_timestamp=market_ts + pd.Timedelta(seconds=received_lag_seconds),
        open=close, high=close + 1, low=close - 1, close=close, volume=1000.0,
    )


class FakeClock:
    def __init__(self, start: pd.Timestamp):
        self.now = start

    def __call__(self) -> pd.Timestamp:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += pd.Timedelta(**kwargs)


class FakeMarketDataProvider(MarketDataProvider):
    """Returns whatever `bars_by_ticker[ticker]` is set to, filtered to the
    requested [start, end) window -- unless `raise_next` is set, in which
    case the next N calls raise instead (simulating an outage).
    """
    def __init__(self):
        self.bars_by_ticker: dict[str, list[Bar]] = {}
        self.quotes_by_ticker: dict[str, object] = {}
        self.raise_next = 0
        self.connected = False
        self.get_bars_calls = 0

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def get_bars(self, ticker, interval, start, end):
        self.get_bars_calls += 1
        if self.raise_next > 0:
            self.raise_next -= 1
            raise ConnectionError("simulated provider outage")
        bars = self.bars_by_ticker.get(ticker, [])
        return [b for b in bars if start <= b.market_timestamp < end]

    def get_latest_bar(self, ticker, interval):
        bars = self.bars_by_ticker.get(ticker, [])
        return bars[-1] if bars else None

    def get_quote(self, ticker):
        return self.quotes_by_ticker.get(ticker)

    def health_check(self):
        return ProviderHealth(True)


def _engine(provider, universe=(TICKER,), clock=None, **config_kwargs) -> MarketDataEngine:
    config = DataConfig(universe=universe, bar_interval=INTERVAL, **config_kwargs)
    return MarketDataEngine(provider, config=config, clock=clock or FakeClock(pd.Timestamp("2024-06-10 09:45:00", tz="UTC")))


def _event_types(events):
    return [e.event_type for e in events]


# -- Normal bar arrival ------------------------------------------------

def test_normal_bar_arrival_emits_new_bar_and_invokes_subscriber(tmp_path):
    provider = FakeMarketDataProvider()
    provider.bars_by_ticker[TICKER] = [_bar(0), _bar(5)]
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))
    received = []
    engine.subscribe(lambda ticker, bar: received.append((ticker, bar)))

    events = engine.poll()

    assert EventType.NEW_BAR in _event_types(events)
    assert len(received) == 2
    assert engine.cache.latest_bar(TICKER).market_timestamp == _bar(5).market_timestamp


# -- Duplicate bars ------------------------------------------------------

def test_duplicate_bars_across_polls_do_not_re_emit(tmp_path):
    provider = FakeMarketDataProvider()
    provider.bars_by_ticker[TICKER] = [_bar(0), _bar(5)]
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))

    first = engine.poll()
    # Second poll with the exact same bars available (provider re-serves
    # the same window) -- nothing new should be ingested.
    second = engine.poll()

    assert EventType.NEW_BAR in _event_types(first)
    assert EventType.NEW_BAR not in _event_types(second)


# -- Missing bars ---------------------------------------------------------

def test_missing_bar_gap_produces_data_invalid_warning_but_still_ingests(tmp_path):
    # Exercises MarketDataEngine._ingest directly (rather than through
    # poll()'s provider fetch window) so both bars land in a single batch
    # regardless of the engine's default lookback -- the gap itself
    # (spec-defined validate_bars behavior) is already covered by
    # tests/test_intraday_bar_validation.py; this test is specifically
    # about the engine still caching/storing despite a warning-only result.
    provider = FakeMarketDataProvider()
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))

    events = engine._ingest(TICKER, [_bar(0), _bar(20)], pd.Timestamp("2024-06-10 10:00:00", tz="UTC"))

    assert EventType.DATA_INVALID in _event_types(events)
    assert EventType.NEW_BAR in _event_types(events)  # warnings don't block ingestion
    assert engine.cache.latest_bar(TICKER).market_timestamp == _bar(20).market_timestamp


# -- Out-of-order bars ----------------------------------------------------

def test_out_of_order_bars_are_rejected_and_not_cached(tmp_path):
    provider = FakeMarketDataProvider()
    provider.bars_by_ticker[TICKER] = [_bar(5), _bar(0)]  # out of order
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))

    events = engine.poll()

    assert EventType.DATA_INVALID in _event_types(events)
    assert EventType.NEW_BAR not in _event_types(events)
    assert engine.cache.latest_bar(TICKER) is None  # fails closed -- nothing cached


# -- Stale data -------------------------------------------------------------

def test_stale_data_emits_data_stale_and_generates_no_new_bar(tmp_path):
    provider = FakeMarketDataProvider()
    old_bar = _bar(0)
    provider.bars_by_ticker[TICKER] = [old_bar]
    clock = FakeClock(pd.Timestamp("2024-06-10 09:31:00", tz="UTC"))
    engine = _engine(provider, clock=clock, bar_store_path=str(tmp_path / "bars.csv"))
    engine.poll()  # ingest the one bar

    clock.advance(minutes=30)  # far beyond 3x the 5-minute interval
    events = engine.poll()

    assert EventType.DATA_STALE in _event_types(events)
    assert EventType.NEW_BAR not in _event_types(events)


# -- Provider timeout / failure, backoff, and reconnect --------------------

def test_provider_failure_marks_unhealthy_after_threshold_and_backs_off(tmp_path):
    provider = FakeMarketDataProvider()
    provider.raise_next = 10  # keep failing
    clock = FakeClock(pd.Timestamp("2024-06-10 09:45:00", tz="UTC"))
    engine = _engine(provider, clock=clock, bar_store_path=str(tmp_path / "bars.csv"),
                      unhealthy_after_failures=2, base_backoff_seconds=1.0, max_backoff_seconds=1.0)

    first = engine.poll()   # failure 1 -- not yet unhealthy
    clock.advance(seconds=5)  # clear the (capped) 1-second backoff before the next attempt
    second = engine.poll()  # failure 2 -- crosses threshold -- PROVIDER_DISCONNECTED
    calls_after_second = provider.get_bars_calls

    third = engine.poll()   # immediately again, still within backoff window -- should be skipped

    assert EventType.PROVIDER_DISCONNECTED not in _event_types(first)
    assert EventType.PROVIDER_DISCONNECTED in _event_types(second)
    assert third == []  # skipped due to backoff, not a new failure event
    assert provider.get_bars_calls == calls_after_second  # confirms get_bars was not called again


def test_provider_reconnect_emits_event_and_resumes(tmp_path):
    provider = FakeMarketDataProvider()
    provider.raise_next = 2
    clock = FakeClock(pd.Timestamp("2024-06-10 09:45:00", tz="UTC"))
    engine = _engine(provider, clock=clock, bar_store_path=str(tmp_path / "bars.csv"),
                      unhealthy_after_failures=2, base_backoff_seconds=1.0, max_backoff_seconds=1.0)

    engine.poll()  # failure 1
    clock.advance(seconds=5)
    engine.poll()  # failure 2 -- unhealthy

    clock.advance(seconds=5)  # past the (capped) 1-second backoff window
    provider.bars_by_ticker[TICKER] = [_bar(10)]  # well inside the lookback window at the new clock time
    events = engine.poll()

    assert EventType.PROVIDER_RECONNECTED in _event_types(events)
    assert EventType.NEW_BAR in _event_types(events)


def test_poll_never_raises_during_outage(tmp_path):
    provider = FakeMarketDataProvider()
    provider.raise_next = 100
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))
    for _ in range(5):
        engine.poll()  # must not raise


# -- Restart recovery -------------------------------------------------------

def test_restart_recovery_backfills_since_last_stored_timestamp(tmp_path):
    store_path = tmp_path / "bars.csv"
    provider = FakeMarketDataProvider()
    provider.bars_by_ticker[TICKER] = [_bar(0), _bar(5)]
    engine = _engine(provider, bar_store_path=str(store_path))
    engine.poll()  # persists bar(0), bar(5) to the store

    # Simulate a restart: a brand-new engine (empty cache) against the same
    # store, with more bars now available upstream.
    provider.bars_by_ticker[TICKER] = [_bar(0), _bar(5), _bar(10), _bar(15)]
    fresh_engine = _engine(provider, clock=FakeClock(pd.Timestamp("2024-06-10 10:00:00", tz="UTC")),
                            bar_store_path=str(store_path))

    events = fresh_engine.recover()

    new_bars = [e.data["bar"] for e in events if e.event_type == EventType.NEW_BAR]
    assert {b.market_timestamp for b in new_bars} == {_bar(10).market_timestamp, _bar(15).market_timestamp}
    assert fresh_engine.cache.latest_bar(TICKER).market_timestamp == _bar(15).market_timestamp


def test_restart_recovery_with_empty_store_backfills_from_lookback_window(tmp_path):
    provider = FakeMarketDataProvider()
    provider.bars_by_ticker[TICKER] = [_bar(0)]
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))

    events = engine.recover()

    assert EventType.NEW_BAR in _event_types(events)


# -- Quote material change --------------------------------------------------

def test_material_quote_change_emits_event(tmp_path):
    from apex.intraday.bar import Quote

    provider = FakeMarketDataProvider()
    provider.bars_by_ticker[TICKER] = []
    now = pd.Timestamp("2024-06-10 09:45:00", tz="UTC")
    provider.quotes_by_ticker[TICKER] = Quote(ticker=TICKER, market_timestamp=now, received_timestamp=now, last=100.0)
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))
    engine.poll()  # caches the first quote, no "previous" to compare against yet

    provider.quotes_by_ticker[TICKER] = Quote(ticker=TICKER, market_timestamp=now, received_timestamp=now, last=105.0)
    events = engine.poll()

    assert EventType.QUOTE_CHANGE in _event_types(events)


def test_immaterial_quote_change_is_not_an_event(tmp_path):
    from apex.intraday.bar import Quote

    provider = FakeMarketDataProvider()
    provider.bars_by_ticker[TICKER] = []
    now = pd.Timestamp("2024-06-10 09:45:00", tz="UTC")
    provider.quotes_by_ticker[TICKER] = Quote(ticker=TICKER, market_timestamp=now, received_timestamp=now, last=100.00)
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))
    engine.poll()

    provider.quotes_by_ticker[TICKER] = Quote(ticker=TICKER, market_timestamp=now, received_timestamp=now, last=100.001)
    events = engine.poll()

    assert EventType.QUOTE_CHANGE not in _event_types(events)


# -- Timezone conversion -----------------------------------------------------

def test_engine_operates_correctly_across_utc_and_eastern_timestamps(tmp_path):
    # Bars arrive with UTC market_timestamps (as FakeMarketDataProvider/real
    # YFinanceMarketDataProvider produce); the engine's own clock uses UTC
    # too -- this test just confirms comparisons/ordering are correct when
    # a bar's timestamp originated in a different tz before conversion.
    provider = FakeMarketDataProvider()
    et_bar = _bar(0)
    et_market_ts = et_bar.market_timestamp.tz_convert("America/New_York")
    bar_from_et = Bar(**{**et_bar.__dict__, "market_timestamp": et_market_ts})
    provider.bars_by_ticker[TICKER] = [bar_from_et]
    engine = _engine(provider, bar_store_path=str(tmp_path / "bars.csv"))

    events = engine.poll()

    assert EventType.NEW_BAR in _event_types(events)
    # Cached timestamp compares equal in absolute time regardless of tz label.
    assert engine.cache.latest_bar(TICKER).market_timestamp == et_bar.market_timestamp
