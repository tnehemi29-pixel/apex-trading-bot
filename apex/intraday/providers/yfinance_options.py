"""yfinance-backed OptionsDataProvider (Phase 2).

Research-only, same caveats as yfinance_market_data.py. Important honesty
limitation, stated explicitly rather than discovered later: **yfinance's
options-chain scrape does not include delta/gamma/theta/vega** -- Yahoo
does not publish Greeks through this API. `OptionQuote.delta/gamma/theta/
vega` are therefore always None from this provider. APEX does not compute
them independently (e.g. via Black-Scholes) as a substitute -- that would
be inventing a value the data source doesn't provide, which spec Phase 2
section 5 explicitly prohibits ("do not substitute theoretical prices...
flag it rather than inventing values"). A future provider with real Greeks
data can populate those fields; this one cannot and does not pretend to.

Similarly, yfinance's option chain is a live snapshot only -- there is no
intraday history of a given contract's quote, so `market_timestamp` is
each contract's `lastTradeDate` (when it last actually traded, which may
be stale) and `received_timestamp` is when APEX fetched the chain.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from apex.intraday.options import OptionQuote
from apex.intraday.providers.base import OptionsDataProvider, ProviderHealth


class YFinanceOptionsProvider(OptionsDataProvider):
    def __init__(self) -> None:
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_chain(self, underlying: str) -> list[OptionQuote]:
        ticker = yf.Ticker(underlying)
        expirations = ticker.options
        if not expirations:
            return []

        received = pd.Timestamp.now(tz="UTC")
        quotes = []
        for expiration in expirations:
            chain = ticker.option_chain(expiration)
            expiration_ts = pd.Timestamp(expiration, tz="UTC")
            quotes.extend(_rows_to_quotes(chain.calls, underlying, "call", expiration_ts, received))
            quotes.extend(_rows_to_quotes(chain.puts, underlying, "put", expiration_ts, received))
        return quotes

    def get_quote(self, option_symbol: str, underlying: str) -> OptionQuote | None:
        for quote in self.get_chain(underlying):
            if quote.option_symbol == option_symbol:
                return quote
        return None

    def health_check(self) -> ProviderHealth:
        try:
            expirations = yf.Ticker("SPY").options
            if not expirations:
                return ProviderHealth(False, "yfinance returned no option expirations for health-check ticker SPY")
            return ProviderHealth(True)
        except Exception as exc:
            return ProviderHealth(False, f"{type(exc).__name__}: {exc}")


def _rows_to_quotes(
    df: pd.DataFrame, underlying: str, call_put: str, expiration: pd.Timestamp, received: pd.Timestamp,
) -> list[OptionQuote]:
    quotes = []
    for _, row in df.iterrows():
        bid = _clean(row.get("bid"))
        ask = _clean(row.get("ask"))
        mid = (bid + ask) / 2 if bid is not None and ask is not None else None
        last_trade = row.get("lastTradeDate")
        market_ts = pd.Timestamp(last_trade) if pd.notna(last_trade) else received
        if market_ts.tzinfo is None:
            market_ts = market_ts.tz_localize("UTC")

        quotes.append(OptionQuote(
            underlying=underlying,
            option_symbol=row["contractSymbol"],
            call_put=call_put,
            strike=float(row["strike"]),
            expiration=expiration,
            market_timestamp=market_ts,
            received_timestamp=received,
            bid=bid,
            ask=ask,
            last=_clean(row.get("lastPrice")),
            mid=mid,
            volume=_clean(row.get("volume")),
            open_interest=_clean(row.get("openInterest")),
            implied_volatility=_clean(row.get("impliedVolatility")),
            # yfinance does not provide Greeks -- see module docstring.
            delta=None, gamma=None, theta=None, vega=None,
        ))
    return quotes


def _clean(value) -> float | None:
    """yfinance represents "not available" inconsistently (NaN, 0 used as a
    real sentinel in some columns, or the key simply absent) -- this only
    filters out NaN/missing, never substitutes a fabricated value.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return float(value)
