"""Options-chain data model (Phase 2 -- see research/intraday_v1_spec.md).

Pure data shape only, for the options layer's future/active research
capability (spec Phase 2, section 5). APEX does not currently trade
options anywhere (apex.execution.portfolio_export's `options` field is
always `[]`) -- this model exists so options-chain data can be ingested
and validated now, without inventing a trading capability that doesn't
exist.

Every Greek/quote field is None when the provider doesn't supply it.
Nothing here computes a theoretical price or a Greek that the data source
didn't actually report -- see apex.intraday.providers.yfinance_options for
why delta/gamma/theta/vega are always None with that provider.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OptionQuote:
    underlying: str
    option_symbol: str
    call_put: str  # "call" | "put"
    strike: float
    expiration: pd.Timestamp
    market_timestamp: pd.Timestamp
    received_timestamp: pd.Timestamp
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    mid: float | None = None
    volume: float | None = None
    open_interest: float | None = None
    implied_volatility: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
