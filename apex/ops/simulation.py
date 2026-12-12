"""Deterministic synthetic market for soak / long-run / release validation (Phase 10, sections 8, 16, 26-27).

This is SIMULATED data, labeled as such wherever it is used; it is never presented as historical market data and nothing here is fitted to a result.
Prices follow seeded geometric random walks with regime segments (drift / volatility) per asset, so the frozen V1 rule sees genuine regime changes
and produces its own entries and exits; intraday bars bridge each day's open to its close. `SimulatedSource` implements the `MarketSource` interface
and can inject the feed failures the validated feed must survive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from apex.intraday.bar import Bar, BarInterval, Quote
from apex.ops.feed import RawSnapshot
from apex.ops.timeutil import session_bounds

UNIVERSE = ("SPY", "IWM", "VEA", "XLF", "TLT", "IEF", "SHY", "AGG")
# (annual drift, annual vol) per regime segment; the frozen rule only trades "Bull / Low Vol"
REGIMES = {"bull_low": (0.30, 0.06), "bull_high": (0.30, 0.30), "bear_low": (-0.20, 0.08), "bear_high": (-0.30, 0.35)}


#: a fixed scenario used by scenario tests and the release check: volatile-bull warm-up, a calm bull (V1 enters), then a violent bear turn on day 3 (V1 exits).
#: It is a coverage device (guarantees entries AND exits in a short window), not a fitted or optimized scenario.
SCENARIO_SEGMENTS = ((-320, "bull_high"), (-30, "bull_low"), (3, "bear_high"))
SCENARIO_SEED = 1


def scenario_market(sessions: int, **kw) -> "SyntheticMarket":
    return SyntheticMarket(seed=kw.pop("seed", SCENARIO_SEED), sessions=sessions, segments=kw.pop("segments", SCENARIO_SEGMENTS), **kw)


def trading_dates(start: str, n: int) -> list[str]:
    from apex.intraday.market_calendar import get_calendar
    end = (pd.Timestamp(start) + pd.Timedelta(days=int(n * 1.6) + 10)).strftime("%Y-%m-%d")
    return [str(d.date()) for d in get_calendar().valid_days(start_date=start, end_date=end)[:n]]


@dataclass
class SyntheticMarket:
    seed: int = 20260919
    tickers: tuple[str, ...] = UNIVERSE
    start: str = "2024-03-01"  # first session date
    sessions: int = 20
    warmup_days: int = 320
    interval: BarInterval = BarInterval.THIRTY_MINUTES
    segment_days: tuple[int, int] = (18, 45)
    regime_names: tuple[str, ...] = tuple(REGIMES)
    # Optional deterministic regime schedule applied to EVERY asset: (day index relative to the first session -- negative = warm-up history, regime name).
    # None: each asset draws its own random segments. Used by scenario tests; never fitted to any result.
    segments: tuple[tuple[int, str], ...] | None = None
    dates: list[str] = field(init=False)
    _daily: dict[str, pd.Series] = field(init=False, repr=False)
    _intraday: dict[tuple[str, str], list[float]] = field(init=False, repr=False)
    regime_log: dict[str, list[tuple[int, str]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.dates = trading_dates(self.start, self.sessions)
        warm_idx = pd.bdate_range(end=pd.Timestamp(self.start) - pd.Timedelta(days=1), periods=self.warmup_days)
        all_idx = list(warm_idx) + [pd.Timestamp(d) for d in self.dates]
        self._daily, self._intraday, self.regime_log = {}, {}, {}
        n_bars = self.bars_per_session()
        for k, tk in enumerate(self.tickers):
            rng = np.random.default_rng([self.seed, k])
            closes, px, segs, i = [], 100.0 + 20 * k, [], 0
            if self.segments is not None:
                sched = sorted((self.warmup_days + d, n) for d, n in self.segments)
                segs = [(max(0, s), n) for s, n in sched]
                for i in range(len(all_idx)):
                    name = next(n for s, n in reversed(sched) if s <= i) if sched[0][0] <= i else sched[0][1]
                    mu, sig = REGIMES[name]
                    closes.append(px := px * float(np.exp(rng.normal(mu / 252, sig / np.sqrt(252)))))
            while i < len(all_idx) and self.segments is None:
                name = self.regime_names[int(rng.integers(len(self.regime_names)))]
                length = int(rng.integers(self.segment_days[0], self.segment_days[1] + 1))
                mu, sig = REGIMES[name]
                segs.append((i, name))
                for _ in range(min(length, len(all_idx) - i)):
                    r = rng.normal(mu / 252, sig / np.sqrt(252))
                    closes.append(px := px * float(np.exp(r)))
                    i += 1
            self.regime_log[tk] = segs
            self._daily[tk] = pd.Series(closes, index=pd.DatetimeIndex(all_idx))
            for d in self.dates:
                pos = self._daily[tk].index.get_loc(pd.Timestamp(d))
                o = float(self._daily[tk].iloc[pos - 1]) if pos > 0 else closes[0]
                c = float(self._daily[tk].iloc[pos])
                sig_day = REGIMES[self._regime_at(tk, pos)][1] / np.sqrt(252) / np.sqrt(n_bars)
                steps = rng.normal(0, sig_day, n_bars)
                path = np.cumsum(steps)
                bridge = path - (np.arange(1, n_bars + 1) / n_bars) * path[-1]  # forces the last intraday price to the day's close
                lp = np.log(o) + (np.log(c) - np.log(o)) * (np.arange(1, n_bars + 1) / n_bars) + bridge
                self._intraday[(tk, d)] = [float(x) for x in np.exp(lp)]

    # ------------------------------------------------------------------ structure
    def bars_per_session(self) -> int:
        b = session_bounds(self.dates[0])
        assert b is not None
        return int((b[1] - b[0]) / pd.Timedelta(self.interval.timedelta))

    def _regime_at(self, tk: str, pos: int) -> str:
        name = self.regime_log[tk][0][1]
        for start, n in self.regime_log[tk]:
            if start <= pos:
                name = n
        return name

    def history(self, ticker: str, session_date: str) -> pd.Series:
        """Completed daily closes strictly before `session_date` (tz-naive index)."""
        s = self._daily[ticker]
        return s[s.index < pd.Timestamp(session_date)]

    def daily_closes(self, ticker: str) -> pd.Series:
        return self._daily[ticker]

    def price_at(self, ticker: str, t: pd.Timestamp) -> float | None:
        d = str(t.tz_convert("America/New_York").date())
        b = session_bounds(d)
        if b is None or (ticker, d) not in self._intraday:
            return None
        k = int(round((t - b[0]) / pd.Timedelta(self.interval.timedelta))) - 1
        px = self._intraday[(ticker, d)]
        return px[k] if 0 <= k < len(px) else None

    def bar(self, ticker: str, t: pd.Timestamp, spread_bps: float = 2.0) -> Bar | None:
        px = self.price_at(ticker, t)
        if px is None:
            return None
        prev = self.price_at(ticker, t - pd.Timedelta(self.interval.timedelta))
        o = prev if prev is not None else px
        hi, lo = max(o, px) * 1.0004, min(o, px) * 0.9996
        return Bar(ticker, self.interval, t, t, o, hi, lo, px, 2_000_000.0)

    def quote(self, ticker: str, t: pd.Timestamp, spread_bps: float = 2.0) -> Quote | None:
        px = self.price_at(ticker, t)
        if px is None:
            return None
        h = px * spread_bps / 1e4 / 2
        return Quote(ticker, t, t, px, px - h, px + h)


@dataclass
class SimulatedSource:
    """MarketSource over a SyntheticMarket, with scheduled feed faults keyed by (ticker, cycle instant)."""
    market: SyntheticMarket
    faults: dict[tuple[str, pd.Timestamp], str] = field(default_factory=dict)  # kind: TIMEOUT|CONNECTION|EMPTY|MALFORMED|STALE|DUPLICATE|OUT_OF_ORDER|MISSING|NAIVE|FUTURE
    backfill_works: bool = True
    calls: int = 0
    _last: dict[str, Bar] = field(default_factory=dict)
    _stale_anchor: dict[str, Bar] = field(default_factory=dict)
    on_fetch: Callable[[str, pd.Timestamp], None] | None = None

    def fetch(self, ticker: str, now: pd.Timestamp) -> RawSnapshot | None:
        self.calls += 1
        if self.on_fetch:
            self.on_fetch(ticker, now)
        kind = self.faults.get((ticker, now))
        step = pd.Timedelta(self.market.interval.timedelta)
        bar = self.market.bar(ticker, now)
        if kind == "TIMEOUT":
            raise TimeoutError("simulated provider timeout")
        if kind == "CONNECTION":
            raise ConnectionError("simulated connection loss")
        if kind == "EMPTY":
            return None
        if kind == "MALFORMED":
            return RawSnapshot([Bar(ticker, self.market.interval, now, now, float("nan"), float("nan"), float("nan"), float("nan"), 1.0)])
        if kind == "NAIVE" and bar is not None:
            return RawSnapshot([Bar(ticker, bar.interval, bar.market_timestamp.tz_localize(None), bar.received_timestamp, bar.open, bar.high, bar.low, bar.close, bar.volume)])
        if kind == "FUTURE" and bar is not None:
            fut = now + pd.Timedelta(hours=1)
            return RawSnapshot([Bar(ticker, bar.interval, fut, fut, bar.open, bar.high, bar.low, bar.close, bar.volume)])
        if kind == "DUPLICATE" and ticker in self._last:
            return RawSnapshot([self._last[ticker]])
        if kind == "OUT_OF_ORDER" and bar is not None:
            older = self.market.bar(ticker, now - step)
            return RawSnapshot([bar, older] if older is not None else [bar])
        if kind == "STALE" and bar is not None:
            anchor = self._stale_anchor.setdefault(ticker, self._last.get(ticker, bar))
            return RawSnapshot([anchor])
        if bar is None:
            return None
        if kind == "MISSING":
            pass  # the bar itself is fine; the gap arises because the previous cycles' bars were never received (see `skip`)
        self._stale_anchor.pop(ticker, None)
        self._last[ticker] = bar
        return RawSnapshot([bar], self.market.quote(ticker, now))

    def backfill(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> list[Bar]:
        if not self.backfill_works:
            raise ConnectionError("simulated backfill outage")
        step = pd.Timedelta(self.market.interval.timedelta)
        out, t = [], start
        while t <= end:
            b = self.market.bar(ticker, t)
            if b is not None:
                out.append(b)
            t += step
        return out
