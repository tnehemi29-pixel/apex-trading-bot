"""Validated market feed (Phase 10, section 16): the only door through which market data reaches the paper engine.

    fetch -> classify failures -> validate -> timestamp-check -> de-duplicate / order-check -> continuity (backfill) -> slices

Failure handling is per asset: one bad asset is excluded from THIS cycle (no entry and no exit is attempted on data APEX has not validated)
while the others proceed. Every problem is returned as a `FeedIssue` for the caller to audit. Nothing here trades or raises into the engine.

Stale-but-authentic bars are passed through with their true timestamp: the runtime's freshness check and the signal layer's staleness rule then
block new entries on them. Bars that cannot be trusted at all (malformed, naive/future timestamps, out of order, a gap that could not be
backfilled) never become a slice.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.intraday.portfolio_engine import MarketDataSlice
from apex.intraday.validation import validate_bars
from apex.ops.timeutil import TimeIntegrityError, is_regular_session, require_aware, session_date


class FeedIssueCode(str, Enum):
    CONNECTION_LOST = "CONNECTION_LOST"
    TIMEOUT = "TIMEOUT"
    EMPTY_RESPONSE = "EMPTY_RESPONSE"
    MALFORMED = "MALFORMED"
    STALE = "STALE"
    DUPLICATE_BAR = "DUPLICATE_BAR"
    MISSING_BARS = "MISSING_BARS"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    TIME_INTEGRITY = "TIME_INTEGRITY"
    BACKFILL_FAILED = "BACKFILL_FAILED"


#: a live provider stamps `received_timestamp` with the wall clock at delivery, which is always a moment AFTER the scheduled cycle instant the feed is polled for
LIVE_RECEIVE_TOLERANCE_SECONDS = 120.0
_PROCESSED_KEEP = 256  # bars remembered per ticker (a 30-minute lookback re-delivers at most a handful)

#: issues after which the asset has NO usable slice this cycle
EXCLUDING = {FeedIssueCode.CONNECTION_LOST, FeedIssueCode.TIMEOUT, FeedIssueCode.EMPTY_RESPONSE, FeedIssueCode.MALFORMED, FeedIssueCode.OUT_OF_ORDER,
             FeedIssueCode.TIME_INTEGRITY, FeedIssueCode.MISSING_BARS, FeedIssueCode.BACKFILL_FAILED}


@dataclass(frozen=True)
class FeedIssue:
    ticker: str
    code: FeedIssueCode
    detail: str


@dataclass
class RawSnapshot:
    bars: list[Bar]
    quote: Quote | None = None


class MarketSource(Protocol):
    def fetch(self, ticker: str, now: pd.Timestamp) -> RawSnapshot | None: ...
    def backfill(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> list[Bar]: ...


class ProviderSource:
    """Production adapter over an `apex.intraday` MarketDataProvider (yfinance today)."""

    def __init__(self, provider: Any, interval: BarInterval = BarInterval.FIVE_MINUTES, lookback: pd.Timedelta | None = None) -> None:
        self.provider, self.interval, self.lookback = provider, interval, lookback or pd.Timedelta(minutes=30)

    def fetch(self, ticker: str, now: pd.Timestamp) -> RawSnapshot | None:
        bars = self.provider.get_bars(ticker, self.interval, now - self.lookback, now)
        return RawSnapshot(list(bars), self.provider.get_quote(ticker)) if bars else None

    def backfill(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> list[Bar]:
        return list(self.provider.get_bars(ticker, self.interval, start, end))

    def connectivity(self) -> tuple[bool, str]:
        """Used by the startup gate when the market is closed: does the provider answer at all?"""
        h = self.provider.health_check()
        return bool(h.healthy), "provider health-check " + ("passed" if h.healthy else f"failed: {h.message}"[:120])


@dataclass
class FeedResult:
    slices: dict[str, MarketDataSlice] = field(default_factory=dict)
    issues: list[FeedIssue] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)  # ticker -> issue code that excluded it this cycle
    recovered: list[str] = field(default_factory=list)  # tickers whose usable data returned this cycle
    backfilled: dict[str, int] = field(default_factory=dict)
    unchanged: dict[str, MarketDataSlice] = field(default_factory=dict)  # only duplicates arrived: the last accepted slice, for staleness judgement
    delivery_lag: dict[str, float] = field(default_factory=dict)  # seconds a delivery was stamped AFTER the cycle instant (live latency); the slice is treated as available at the instant

    @property
    def all_failed(self) -> bool:
        return bool(self.excluded) and not self.slices


def _finite(*xs: float | None) -> bool:
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


class ValidatedFeed:
    def __init__(self, source: MarketSource, interval: BarInterval = BarInterval.FIVE_MINUTES, max_age_seconds: float = 900.0, gap_factor: float = 1.5,
                 receive_tolerance_seconds: float = 0.0) -> None:
        self.source, self.interval, self.max_age_seconds, self.gap_factor = source, interval, max_age_seconds, gap_factor
        self.receive_tolerance = pd.Timedelta(seconds=receive_tolerance_seconds)  # how far past the cycle instant a delivery may be stamped (network latency); a bar's own time gets none
        self.last_accepted: dict[str, pd.Timestamp] = {}
        self._excluded_prev: set[str] = set()
        self._last_slice: dict[str, MarketDataSlice] = {}
        # bar timestamps already validated per ticker: a real provider answers a lookback WINDOW, so every poll re-delivers bars an earlier poll already processed
        self._processed: dict[str, set[pd.Timestamp]] = {}

    # ------------------------------------------------------------------ classification
    @staticmethod
    def _classify_exception(exc: Exception) -> tuple[FeedIssueCode, str]:
        if isinstance(exc, TimeoutError):
            return FeedIssueCode.TIMEOUT, "provider timed out"
        if isinstance(exc, (ConnectionError, OSError)):
            return FeedIssueCode.CONNECTION_LOST, f"{type(exc).__name__}"
        return FeedIssueCode.MALFORMED, f"unparseable response ({type(exc).__name__})"

    def _bar_problems(self, ticker: str, bars: list[Any], now: pd.Timestamp) -> tuple[FeedIssueCode, str] | None:
        for b in bars:
            if not isinstance(b, Bar) or b.ticker != ticker:
                return FeedIssueCode.MALFORMED, "response contains a non-bar or another ticker's bar"
            if not _finite(b.open, b.high, b.low, b.close, b.volume):
                return FeedIssueCode.MALFORMED, f"non-finite OHLCV at {b.market_timestamp}"
            try:
                m, r = require_aware(b.market_timestamp, "market_timestamp"), require_aware(b.received_timestamp, "received_timestamp")
            except TimeIntegrityError as exc:
                return FeedIssueCode.TIME_INTEGRITY, str(exc)
            if m > now or r > now + self.receive_tolerance:
                return FeedIssueCode.TIME_INTEGRITY, f"bar at {m} (received {r}) is in the future relative to {now}"
            if m > r:
                return FeedIssueCode.TIME_INTEGRITY, f"bar market_timestamp {m} is after its received_timestamp {r}"
        return None

    def _expected_grid(self, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
        step = pd.Timedelta(self.interval.timedelta)
        out, t = [], start
        while t <= end:
            out.append(t)
            t += step
        return out

    def _needs_continuity(self, last: pd.Timestamp, new: pd.Timestamp) -> bool:
        if new - last <= pd.Timedelta(self.interval.timedelta) * self.gap_factor:
            return False
        # an overnight / weekend / holiday gap is expected: only a gap INSIDE one regular session is a missing-bar problem
        return session_date(last) == session_date(new) and is_regular_session(last) and is_regular_session(new)

    # ------------------------------------------------------------------ one ticker
    def _poll_one(self, ticker: str, now: pd.Timestamp, res: FeedResult) -> None:
        def issue(code: FeedIssueCode, detail: str) -> None:
            res.issues.append(FeedIssue(ticker, code, detail))
            if code in EXCLUDING:
                res.excluded[ticker] = code.value

        try:
            snap = self.source.fetch(ticker, now)
        except Exception as exc:  # noqa: BLE001 -- provider failures are data, not crashes
            issue(*self._classify_exception(exc))
            return
        if snap is None or not getattr(snap, "bars", None):
            issue(FeedIssueCode.EMPTY_RESPONSE, "provider returned no bars")
            return
        bars = list(snap.bars)
        bad = self._bar_problems(ticker, bars, now)
        if bad is not None:
            issue(*bad)
            return
        if any(b.market_timestamp < a.market_timestamp for a, b in zip(bars, bars[1:])):
            issue(FeedIssueCode.OUT_OF_ORDER, "bars within the response are out of order")
            return
        last = self.last_accepted.get(ticker)
        processed = self._processed.setdefault(ticker, set())
        fresh: list[Bar] = []
        seen: set[pd.Timestamp] = set()
        redelivered = 0
        for b in bars:
            ts = require_aware(b.market_timestamp)
            if ts in seen:
                res.issues.append(FeedIssue(ticker, FeedIssueCode.DUPLICATE_BAR, f"bar at {ts} appears twice in one response; ignored"))
                continue
            seen.add(ts)
            if ts in processed or (last is not None and ts == last):
                redelivered += 1  # the lookback window overlaps the previous poll: expected, not a data-quality event by itself
                continue
            if last is not None and ts < last:  # older than the newest accepted bar AND never processed: a bar that arrived late
                issue(FeedIssueCode.OUT_OF_ORDER, f"bar at {ts} precedes the last accepted bar {last}")
                return
            fresh.append(b)
        if not fresh and redelivered:
            res.issues.append(FeedIssue(ticker, FeedIssueCode.DUPLICATE_BAR, f"only already-processed bars arrived ({redelivered}); nothing new"))
        v = validate_bars(fresh)
        hard = [e for e in v.errors if "duplicate" not in e and "out-of-order" not in e]
        if hard:
            issue(FeedIssueCode.MALFORMED, hard[0])
            return
        use = fresh
        if fresh and last is not None and self._needs_continuity(last, require_aware(fresh[0].market_timestamp)):
            step = pd.Timedelta(self.interval.timedelta)
            gap_start, gap_end = last + step, require_aware(fresh[0].market_timestamp) - step
            try:
                filled = sorted(self.source.backfill(ticker, gap_start, gap_end), key=lambda b: b.market_timestamp)
            except Exception as exc:  # noqa: BLE001
                filled = []
                issue(FeedIssueCode.BACKFILL_FAILED, f"backfill raised {type(exc).__name__}")
                return
            got = [require_aware(b.market_timestamp) for b in filled if isinstance(b, Bar) and self._bar_problems(ticker, [b], now) is None]
            if got != self._expected_grid(gap_start, gap_end):
                issue(FeedIssueCode.MISSING_BARS, f"gap {gap_start}..{gap_end} could not be backfilled contiguously ({len(got)} of {len(self._expected_grid(gap_start, gap_end))} bars)")
                return
            res.backfilled[ticker] = len(got)
            use = filled + fresh
        if not use:  # only duplicates arrived: nothing new to decide on; the caller judges the age of what it already has
            if ticker in self._last_slice:
                res.unchanged[ticker] = self._last_slice[ticker]
            return
        newest = use[-1]
        self.last_accepted[ticker] = require_aware(newest.market_timestamp)
        processed.update(require_aware(b.market_timestamp) for b in use)
        if len(processed) > _PROCESSED_KEEP:  # bounded: the newest bars are the only ones a lookback window can re-deliver
            processed.difference_update(sorted(processed)[: len(processed) - _PROCESSED_KEEP])
        age = (now - require_aware(newest.market_timestamp)).total_seconds()
        if age > self.max_age_seconds:
            res.issues.append(FeedIssue(ticker, FeedIssueCode.STALE, f"newest bar is {age:.0f}s old (limit {self.max_age_seconds:.0f}s); entries on it are blocked downstream"))
        newest, quote, lag = self._as_of(newest, snap.quote, now)
        if lag > 0:
            res.delivery_lag[ticker] = lag
        res.slices[ticker] = self._last_slice[ticker] = MarketDataSlice(bar=newest, quote=quote)

    def _as_of(self, bar: Bar, quote: Quote | None, now: pd.Timestamp) -> tuple[Bar, Quote | None, float]:
        """A delivery stamped a moment after the cycle instant (live network latency, already bounded by the receive tolerance) IS the bar that was complete at the instant: it is treated as
        available then, so downstream look-ahead checks compare like with like, and the real lag is reported. A quote that is not usable (its own time is after the instant, or it arrived
        outside the tolerance) is dropped -- the bar alone is sufficient -- never used and never allowed to exclude the asset."""
        lag = max(0.0, (require_aware(bar.received_timestamp) - now).total_seconds())
        if lag > 0:
            bar = dataclasses.replace(bar, received_timestamp=now)
        if quote is not None:
            try:
                qm, qr = require_aware(quote.market_timestamp, "quote market_timestamp"), require_aware(quote.received_timestamp, "quote received_timestamp")
            except TimeIntegrityError:
                return bar, None, lag
            if qm > now or qr > now + self.receive_tolerance or qm > qr:
                return bar, None, lag
            if qr > now:
                lag = max(lag, (qr - now).total_seconds())
                quote = dataclasses.replace(quote, received_timestamp=now)
        return bar, quote, lag

    def last_slice(self, ticker: str) -> MarketDataSlice | None:
        return self._last_slice.get(ticker)

    # ------------------------------------------------------------------ public
    def probe(self, tickers: list[str], now: pd.Timestamp) -> FeedResult:
        """A poll that leaves NO state behind (used by the startup gate: probing must not consume the first real bar as a 'duplicate')."""
        saved = (dict(self.last_accepted), set(self._excluded_prev), dict(self._last_slice), {k: set(v) for k, v in self._processed.items()})
        try:
            return self.poll(tickers, now)
        finally:
            self.last_accepted, self._excluded_prev, self._last_slice, self._processed = saved

    def poll(self, tickers: list[str], now: pd.Timestamp) -> FeedResult:
        now = require_aware(now, "now")
        res = FeedResult()
        for t in tickers:
            self._poll_one(t, now, res)
        res.recovered = sorted(t for t in self._excluded_prev if t in res.slices)
        self._excluded_prev = (self._excluded_prev - set(res.slices)) | set(res.excluded)
        return res
