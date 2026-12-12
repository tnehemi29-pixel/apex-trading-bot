"""The validated feed against a provider that answers a lookback WINDOW (the real yfinance behavior), found by rehearsing on real bars (Phase 11).

Before this fix every poll after the first re-delivered bars the feed had already processed, treated them as OUT_OF_ORDER and excluded the asset: with the real provider most
cycles would have had no usable data. The simulated source of the earlier phases returns only the newest bar, so nothing tested it.
"""

import pandas as pd

from apex.intraday.bar import Bar, BarInterval
from apex.ops.feed import EXCLUDING, FeedIssueCode, ProviderSource, RawSnapshot, ValidatedFeed

STEP = pd.Timedelta(minutes=5)
OPEN = pd.Timestamp("2026-09-18 13:30", tz="UTC")  # 09:30 ET


def bar(i: int, ticker: str = "SPY", received: pd.Timestamp | None = None) -> Bar:
    t = OPEN + STEP * i
    px = 100.0 + i * 0.01
    return Bar(ticker, BarInterval.FIVE_MINUTES, t, received or (t + STEP), px, px + 0.05, px - 0.05, px, 10_000.0)


class WindowSource:
    """Like ProviderSource over yfinance: every fetch returns the bars that STARTED in [now - lookback, now) -- complete bars only, oldest first, overlapping the previous poll."""

    def __init__(self, n_bars: int = 78, lookback: pd.Timedelta = pd.Timedelta(minutes=30), drop: set[int] | None = None) -> None:
        self.bars = [bar(i) for i in range(n_bars) if i not in (drop or set())]
        self.lookback = lookback
        self.fetches = 0

    def fetch(self, ticker: str, now: pd.Timestamp) -> RawSnapshot | None:
        self.fetches += 1
        got = [b for b in self.bars if now - self.lookback <= b.market_timestamp and b.market_timestamp + STEP <= now]
        return RawSnapshot(got) if got else None

    def backfill(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> list[Bar]:
        return [b for b in self.bars if start <= b.market_timestamp <= end]


def cycle(i: int) -> pd.Timestamp:
    return OPEN + STEP * (i + 1)  # the poll at the end of bar i


def test_overlapping_lookback_windows_are_normal_not_out_of_order():
    feed = ValidatedFeed(WindowSource())
    for i in range(60):
        r = feed.poll(["SPY"], cycle(i))
        assert "SPY" in r.slices and r.excluded == {} and r.issues == [], (i, r.issues)
        assert r.slices["SPY"].bar.market_timestamp == OPEN + STEP * i  # always the NEWEST completed bar
    assert feed.last_accepted["SPY"] == OPEN + STEP * 59


def test_a_poll_that_brings_nothing_new_is_still_flagged_as_a_duplicate_but_does_not_exclude():
    feed = ValidatedFeed(WindowSource())
    feed.poll(["SPY"], cycle(10))
    r = feed.poll(["SPY"], cycle(10))
    assert [i.code for i in r.issues] == [FeedIssueCode.DUPLICATE_BAR] and "SPY" not in r.excluded and "SPY" in r.unchanged


def test_a_late_arriving_older_bar_that_was_never_processed_is_still_out_of_order():
    src = WindowSource(drop={8})  # bar 8 is absent from the earlier polls ...
    feed = ValidatedFeed(src, gap_factor=100.0)  # (continuity backfill is not what is under test here)
    feed.poll(["SPY"], cycle(10))
    src.bars.append(bar(8))
    src.bars.sort(key=lambda b: b.market_timestamp)  # ... and shows up late
    r = feed.poll(["SPY"], cycle(11))
    assert r.issues and r.issues[0].code == FeedIssueCode.OUT_OF_ORDER and r.excluded == {"SPY": "OUT_OF_ORDER"} and FeedIssueCode.OUT_OF_ORDER in EXCLUDING


def test_a_duplicate_inside_one_response_is_flagged():
    class Dup(WindowSource):
        def fetch(self, ticker, now):
            s = super().fetch(ticker, now)
            return RawSnapshot([*s.bars, s.bars[-1]]) if s else s
    r = ValidatedFeed(Dup()).poll(["SPY"], cycle(10))
    assert [i.code for i in r.issues] == [FeedIssueCode.DUPLICATE_BAR] and "twice in one response" in r.issues[0].detail and "SPY" in r.slices


def test_a_restarted_process_accepts_the_whole_window_and_a_gap_inside_the_session_is_still_backfilled():
    src = WindowSource()
    a = ValidatedFeed(src)
    a.poll(["SPY"], cycle(10))
    b = ValidatedFeed(src)  # a NEW process: no memory of what the old one processed
    r = b.poll(["SPY"], cycle(11))
    assert "SPY" in r.slices and r.issues == [] and r.slices["SPY"].bar.market_timestamp == OPEN + STEP * 11
    r = b.poll(["SPY"], cycle(16))  # cycles 12..15 were never polled: bars 12..15 arrive in the window with 16 -> processed in order, nothing missing
    assert "SPY" in r.slices and r.issues == [] and r.slices["SPY"].bar.market_timestamp == OPEN + STEP * 16


def test_a_real_gap_in_the_provider_data_is_still_reported_as_missing_bars():
    src = WindowSource(drop={13, 14})
    feed = ValidatedFeed(src)
    feed.poll(["SPY"], cycle(12))
    r = feed.poll(["SPY"], cycle(15))
    assert r.excluded == {"SPY": "MISSING_BARS"}, r.issues


def test_the_probe_leaves_no_state_behind_including_processed_bars():
    feed = ValidatedFeed(WindowSource())
    feed.probe(["SPY"], cycle(10))
    assert feed.last_accepted == {} and not feed._processed.get("SPY")
    r = feed.poll(["SPY"], cycle(10))  # the first real poll still sees every bar as new
    assert "SPY" in r.slices and r.issues == []


def test_the_processed_memory_is_bounded():
    feed = ValidatedFeed(WindowSource(n_bars=400, lookback=pd.Timedelta(minutes=30)))
    for i in range(6, 400):
        feed.poll(["SPY"], cycle(i))
    assert len(feed._processed["SPY"]) <= 256


def test_the_provider_adapter_is_the_production_path():
    class Prov:
        def __init__(self, src): self.src = src
        def get_bars(self, ticker, interval, start, end): return [b for b in self.src.bars if start <= b.market_timestamp < end]
        def get_quote(self, ticker): return None
    src = WindowSource()
    feed = ValidatedFeed(ProviderSource(Prov(src), BarInterval.FIVE_MINUTES))
    for i in range(10, 30):
        r = feed.poll(["SPY"], cycle(i))
        assert r.issues == [] and "SPY" in r.slices and r.slices["SPY"].quote is None


# ---- delivery latency: the live defect that the replay rehearsal masked (first real session, 2026-09-24: every bar rejected as "in the future") ----
class LatentSource(WindowSource):
    """A live provider: bars are stamped `received` with the wall clock at delivery, i.e. a moment AFTER the scheduled cycle instant."""

    def __init__(self, latency_seconds: float, **kw) -> None:
        super().__init__(**kw)
        self.latency = pd.Timedelta(seconds=latency_seconds)

    def fetch(self, ticker, now):
        import dataclasses
        s = super().fetch(ticker, now)
        return RawSnapshot([dataclasses.replace(b, received_timestamp=now + self.latency) for b in s.bars]) if s else s


def test_a_delivery_a_moment_after_the_cycle_instant_is_rejected_without_a_tolerance_and_accepted_with_one():
    strict = ValidatedFeed(LatentSource(2.0)).poll(["SPY"], cycle(10))
    assert strict.excluded == {"SPY": "TIME_INTEGRITY"}  # the default stays strict: the simulations and every earlier test are unchanged
    live = ValidatedFeed(LatentSource(2.0), receive_tolerance_seconds=120.0)
    for i in range(10, 30):
        r = live.poll(["SPY"], cycle(i))
        assert "SPY" in r.slices and r.issues == [], (i, r.issues)


def test_the_tolerance_is_for_latency_only():
    live = ValidatedFeed(LatentSource(600.0), receive_tolerance_seconds=120.0)
    assert live.poll(["SPY"], cycle(10)).excluded == {"SPY": "TIME_INTEGRITY"}  # delivered ten minutes "after" the instant: not latency

    class FutureBar(WindowSource):
        def fetch(self, ticker, now):
            s = super().fetch(ticker, now)
            fut = bar(200)  # a bar whose own time is hours ahead of now
            return RawSnapshot([*s.bars, fut])
    assert ValidatedFeed(FutureBar(), receive_tolerance_seconds=120.0).poll(["SPY"], cycle(10)).excluded == {"SPY": "TIME_INTEGRITY"}  # the bar's own time gets no tolerance


def test_the_production_feed_is_built_with_the_live_tolerance():
    import inspect
    from apex.ops import cli_run, feed
    assert feed.LIVE_RECEIVE_TOLERANCE_SECONDS == 120.0
    assert "receive_tolerance_seconds=LIVE_RECEIVE_TOLERANCE_SECONDS" in inspect.getsource(cli_run._real_components)


# ---- the engine's own look-ahead check compares receipt with the evaluation instant: a within-tolerance delivery is treated as available AT the instant ----
class QuotedSource(LatentSource):
    def __init__(self, latency_seconds, quote_fn, **kw):
        super().__init__(latency_seconds, **kw)
        self.quote_fn = quote_fn

    def fetch(self, ticker, now):
        s = super().fetch(ticker, now)
        return RawSnapshot(s.bars, self.quote_fn(ticker, now)) if s else s


def _q(ticker, m, r):
    from apex.intraday.bar import Quote
    return Quote(ticker, m, r, last=100.0)


def test_a_within_tolerance_delivery_is_treated_as_available_at_the_instant_and_the_lag_is_reported():
    src = QuotedSource(0.6, lambda tk, now: _q(tk, now, now + pd.Timedelta(seconds=0.9)))
    r = ValidatedFeed(src, receive_tolerance_seconds=120.0).poll(["SPY"], cycle(10))
    sl = r.slices["SPY"]
    assert sl.bar.received_timestamp == cycle(10) and sl.quote.received_timestamp == cycle(10)  # nothing is "after the evaluation instant" any more
    assert sl.bar.market_timestamp == OPEN + STEP * 10  # the bar's own time is untouched
    assert abs(r.delivery_lag["SPY"] - 0.9) < 1e-6 and r.issues == []
    assert not ValidatedFeed(WindowSource(), receive_tolerance_seconds=120.0).poll(["SPY"], cycle(10)).delivery_lag  # no latency, nothing to report


def test_an_unusable_quote_is_dropped_and_never_excludes_the_asset():
    for fn in (lambda tk, now: _q(tk, now + pd.Timedelta(minutes=1), now + pd.Timedelta(minutes=1)),  # a quote from the future
               lambda tk, now: _q(tk, now, now + pd.Timedelta(minutes=10)),  # delivered far too late
               lambda tk, now: _q(tk, pd.Timestamp("2026-09-18 13:30:00"), now)):  # naive timestamp
        r = ValidatedFeed(QuotedSource(0.5, fn), receive_tolerance_seconds=120.0).poll(["SPY"], cycle(10))
        assert "SPY" in r.slices and r.slices["SPY"].quote is None and r.excluded == {}


def test_the_engine_accepts_the_slice_a_latent_live_feed_produces():
    from apex.intraday.validation import validate_bars
    r = ValidatedFeed(QuotedSource(0.4, lambda tk, now: _q(tk, now, now + pd.Timedelta(seconds=0.5))), receive_tolerance_seconds=120.0).poll(["SPY"], cycle(10))
    assert validate_bars([r.slices["SPY"].bar]).errors == []


# ---- per-asset isolation in the signal source (real Yahoo daily history for one ETF had a missing session; the whole signal engine failed) ----
def test_one_assets_bad_daily_history_skips_only_that_asset(tmp_path):
    from apex.data.validation.checks import DataIntegrityError
    from apex.intraday.portfolio_engine import MarketDataSlice
    from apex.ops.signals import FrozenV1SignalSource, load_frozen_definition
    from tests.p10_fixtures import make_env, plan
    ops, market = make_env(tmp_path, 2)
    m = ops.gov.manifests.load_active("APEX-V1")
    bad = market.tickers[0]

    def history(ticker, day):
        if ticker == bad:
            raise DataIntegrityError(f"{ticker}: missing values found: {{'close': 1}}")
        return market.history(ticker, day)
    src = FrozenV1SignalSource(load_frozen_definition(ops.gov, m.artifact_hash), history, m.model_version, m.strategy_version)
    t = plan(market).cycle_times[3]
    slices = {tk: MarketDataSlice(bar=market.bar(tk, t)) for tk in market.tickers}
    obs = src.observations(t, slices)
    assert bad not in {o.ticker for o in obs} and {o.ticker for o in obs} == set(market.tickers) - {bad}
    assert "DataIntegrityError" in src.skipped[bad] and "missing values" in src.skipped[bad] and list(src.skipped) == [bad]
