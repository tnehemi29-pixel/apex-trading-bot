"""Validation for intraday bars and option quotes (Phase 2, spec section 7).

Mirrors apex.execution.portfolio_export_validation's fail-closed
ValidationResult shape (errors block, warnings don't) as a separate, local
dataclass rather than importing that module -- the data layer should not
depend on the execution layer. Never silently repairs questionable data;
callers (apex.intraday.engine) must refuse to cache/store a batch that
fails validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from apex.intraday.bar import Bar
from apex.intraday.options import OptionQuote


@dataclass
class ValidationResult:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors


def validate_bars(bars: list[Bar]) -> ValidationResult:
    """Validates one batch of bars for (expected to be) one ticker/interval.
    Does not compare against previously-stored bars -- that cross-batch
    continuity check (duplicate of an already-persisted bar, gap since the
    last stored bar) is the data engine's job, since only it knows what was
    already stored.
    """
    result = ValidationResult()
    if not bars:
        return result

    tickers = {b.ticker for b in bars}
    intervals = {b.interval for b in bars}
    if len(tickers) > 1:
        result.errors.append(f"batch mixes multiple tickers: {tickers}")
    if len(intervals) > 1:
        result.errors.append(f"batch mixes multiple intervals: {intervals}")

    seen_timestamps = set()
    prev_ts = None
    for i, bar in enumerate(bars):
        if bar.market_timestamp in seen_timestamps:
            result.errors.append(f"duplicate market_timestamp in batch: {bar.market_timestamp}")
        seen_timestamps.add(bar.market_timestamp)

        if prev_ts is not None:
            if bar.market_timestamp < prev_ts:
                result.errors.append(f"out-of-order bar at index {i}: {bar.market_timestamp} precedes {prev_ts}")
            else:
                gap = bar.market_timestamp - prev_ts
                expected = bar.interval.timedelta
                if gap > expected * 2:
                    result.warnings.append(
                        f"gap of {gap} between {prev_ts} and {bar.market_timestamp} "
                        f"exceeds 2x the expected {expected} interval -- possible missing bar(s)"
                    )
        prev_ts = bar.market_timestamp

        if bar.high < bar.low:
            result.errors.append(f"bar at {bar.market_timestamp}: high ({bar.high}) < low ({bar.low})")
        if not (bar.low <= bar.open <= bar.high):
            result.errors.append(f"bar at {bar.market_timestamp}: open ({bar.open}) outside [low, high]")
        if not (bar.low <= bar.close <= bar.high):
            result.errors.append(f"bar at {bar.market_timestamp}: close ({bar.close}) outside [low, high]")
        for field_name in ("open", "high", "low", "close"):
            if getattr(bar, field_name) < 0:
                result.errors.append(f"bar at {bar.market_timestamp}: {field_name} is negative")
        if bar.volume < 0:
            result.errors.append(f"bar at {bar.market_timestamp}: volume is negative")
        if bar.bid is not None and bar.ask is not None and bar.bid > bar.ask:
            result.errors.append(f"bar at {bar.market_timestamp}: bid ({bar.bid}) > ask ({bar.ask})")

    return result


def validate_option_quote(quote: OptionQuote) -> ValidationResult:
    result = ValidationResult()
    if quote.strike is None or quote.strike <= 0:
        result.errors.append(f"{quote.option_symbol}: strike must be positive, got {quote.strike!r}")
    if quote.call_put not in ("call", "put"):
        result.errors.append(f"{quote.option_symbol}: call_put must be 'call' or 'put', got {quote.call_put!r}")
    if quote.expiration is None or pd.isna(quote.expiration):
        result.errors.append(f"{quote.option_symbol}: expiration is missing/invalid")
    if quote.bid is not None and quote.ask is not None and quote.bid > quote.ask:
        result.errors.append(f"{quote.option_symbol}: bid ({quote.bid}) > ask ({quote.ask})")
    if quote.volume is not None and quote.volume < 0:
        result.errors.append(f"{quote.option_symbol}: volume is negative")
    if quote.open_interest is not None and quote.open_interest < 0:
        result.errors.append(f"{quote.option_symbol}: open_interest is negative")
    if quote.implied_volatility is not None and quote.implied_volatility < 0:
        result.errors.append(f"{quote.option_symbol}: implied_volatility is negative")
    if (
        quote.expiration is not None and not pd.isna(quote.expiration)
        and quote.expiration < quote.market_timestamp.normalize()
    ):
        result.warnings.append(
            f"{quote.option_symbol}: expiration ({quote.expiration.date()}) is before the quote's "
            f"market_timestamp -- likely an expired contract still present in the chain"
        )
    return result


def validate_chain(quotes: list[OptionQuote]) -> ValidationResult:
    result = ValidationResult()
    seen_symbols = set()
    for quote in quotes:
        if quote.option_symbol in seen_symbols:
            result.errors.append(f"duplicate option_symbol in chain: {quote.option_symbol}")
        seen_symbols.add(quote.option_symbol)
        sub = validate_option_quote(quote)
        result.errors.extend(sub.errors)
        result.warnings.extend(sub.warnings)
    return result
